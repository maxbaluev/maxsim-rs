//! # maxsim
//!
//! Late-interaction **MaxSim** scoring for multi-vector retrieval, in pure, dependency-free Rust.
//!
//! ## What is late interaction?
//!
//! Classical dense retrieval pools an entire query or document into a *single* vector and
//! compares them with one dot product. That early compression discards token-level structure.
//! **Late interaction**, introduced by ColBERT (Khattab & Zaharia, *SIGIR 2020*), instead keeps
//! one embedding *per token* and defers the interaction to scoring time. The relevance of a
//! document to a query is the **MaxSim** aggregate:
//!
//! ```text
//! score(Q, D) = Σ_i  max_j  sim(q_i, d_j)
//! ```
//!
//! For each query token `q_i`, find its single best-matching document token `d_j` (the `max`
//! over document tokens), then sum those per-query-token maxima. Intuitively: every query term
//! gets to "find its evidence" anywhere in the document, and the score is how well the document
//! covers the query, term by term. This preserves fine-grained matching that single-vector
//! pooling throws away, which is why late interaction reranking is markedly more faithful than
//! cosine over pooled embeddings. ColPali (Faysse et al., 2024) extends the same MaxSim
//! aggregate to *visual* patch embeddings, scoring document-image patches against query tokens.
//!
//! The similarity primitive here is **cosine similarity**; ColBERT typically operates on
//! L2-normalized embeddings, in which case cosine reduces to a plain dot product. See
//! [`max_sim_normalized`] for that fast path.
//!
//! ## Quick start
//!
//! ```
//! use maxsim::{max_sim, rank};
//!
//! // Each "token" is a vector; a query or document is a sequence of token vectors.
//! let query = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
//!
//! let doc_a = vec![vec![1.0, 0.0], vec![0.0, 1.0]]; // covers both query tokens
//! let doc_b = vec![vec![1.0, 0.0], vec![1.0, 0.0]]; // only covers the first
//!
//! assert!(max_sim(&query, &doc_a) > max_sim(&query, &doc_b));
//!
//! let docs = vec![doc_b, doc_a];
//! let ranking = rank(&query, &docs);
//! assert_eq!(ranking[0].0, 1); // doc_a (index 1) ranks first
//! ```
//!
//! ## Edge-case policy
//!
//! The library never panics on malformed input:
//! * An empty query or an empty document yields a score of `0.0`.
//! * Token vectors of mismatched dimensionality contribute `0.0` to their pairwise similarity
//!   (the pair is treated as orthogonal) rather than aborting the whole score.
//! * A zero-norm token has cosine similarity `0.0` against everything (no division by zero).

#![forbid(unsafe_code)]

/// Cosine similarity between two equal-length vectors.
///
/// Computes `dot(a, b) / (‖a‖ · ‖b‖)`. The result lies in `[-1.0, 1.0]` for finite,
/// non-degenerate input.
///
/// ## Edge cases (never panics)
/// * If either vector has zero norm (e.g. the all-zeros vector), returns `0.0` instead of
///   dividing by zero.
/// * If the two vectors have different lengths, returns `0.0` (treated as orthogonal). This
///   keeps a single malformed token from poisoning an entire [`max_sim`] aggregate.
///
/// ```
/// use maxsim::cosine;
///
/// let a = [1.0, 0.0, 0.0];
/// let b = [1.0, 0.0, 0.0];
/// assert!((cosine(&a, &b) - 1.0).abs() < 1e-6);
///
/// let c = [0.0, 1.0, 0.0];
/// assert!(cosine(&a, &c).abs() < 1e-6); // orthogonal
/// ```
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Dot product between two equal-length vectors; `0.0` on a length mismatch.
///
/// When both query and document token vectors are L2-normalized, the dot product *is* the
/// cosine similarity, which lets the caller skip the per-pair norm computation. See
/// [`max_sim_normalized`].
fn dot(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// ColBERT-style late-interaction **MaxSim** score of a document for a query.
///
/// Both `query` and `doc` are sequences of token embeddings (`&[Vec<f32>]`): each inner `Vec`
/// is one token's vector. The score is
///
/// ```text
/// score(query, doc) = Σ_i  max_j  cosine(query[i], doc[j])
/// ```
///
/// For every query token, the most similar document token is selected (the `max` over `j`), and
/// those maxima are summed. The result is *unbounded above* — it grows with query length —
/// because it is a sum, not a mean. That is intentional and matches the original formulation;
/// scores are only meaningful *relative to each other for a fixed query*, which is exactly what
/// ranking needs.
///
/// ## Edge cases (never panics)
/// * An empty `query` or empty `doc` returns `0.0`.
/// * Mismatched per-token dimensions contribute `0.0` for that pair (see [`cosine`]).
///
/// ```
/// use maxsim::max_sim;
///
/// let query = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
/// let doc = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
/// // Each query token finds an exact match (cosine 1.0), so the score is ~2.0.
/// assert!((max_sim(&query, &doc) - 2.0).abs() < 1e-6);
///
/// assert_eq!(max_sim(&[], &doc), 0.0);
/// assert_eq!(max_sim(&query, &[]), 0.0);
/// ```
pub fn max_sim(query: &[Vec<f32>], doc: &[Vec<f32>]) -> f32 {
    max_sim_with(query, doc, cosine)
}

/// MaxSim using the **dot product** as the per-pair similarity — the fast path for
/// pre-normalized embeddings.
///
/// ColBERT embeddings are typically L2-normalized at index/encode time. Once that holds,
/// `cosine(a, b) == dot(a, b)`, so [`max_sim`] would redundantly recompute both norms for every
/// `(query_token, doc_token)` pair. This variant skips that work and is meaningfully faster on
/// large documents.
///
/// ## Tradeoff
/// Correctness depends on the caller's invariant: **inputs must already be L2-normalized.** If
/// they are not, the returned value is a raw dot-product aggregate, not a cosine MaxSim, and is
/// not comparable to [`max_sim`] output. Normalize once up front (see [`l2_normalize_tokens`])
/// and reuse the normalized vectors across many scorings.
///
/// ```
/// use maxsim::{max_sim, max_sim_normalized, l2_normalize_tokens};
///
/// let query = vec![vec![3.0, 4.0], vec![0.0, 2.0]];
/// let doc = vec![vec![1.0, 0.0], vec![0.0, 5.0]];
///
/// let qn = l2_normalize_tokens(&query);
/// let dn = l2_normalize_tokens(&doc);
///
/// // Cosine MaxSim on raw vectors equals dot-product MaxSim on normalized vectors.
/// let a = max_sim(&query, &doc);
/// let b = max_sim_normalized(&qn, &dn);
/// assert!((a - b).abs() < 1e-5);
/// ```
pub fn max_sim_normalized(query: &[Vec<f32>], doc: &[Vec<f32>]) -> f32 {
    max_sim_with(query, doc, dot)
}

/// Shared MaxSim kernel parameterized over the per-pair similarity function.
fn max_sim_with(query: &[Vec<f32>], doc: &[Vec<f32>], sim: fn(&[f32], &[f32]) -> f32) -> f32 {
    if query.is_empty() || doc.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f32;
    for q in query {
        let mut best = f32::NEG_INFINITY;
        for d in doc {
            let s = sim(q, d);
            if s > best {
                best = s;
            }
        }
        // `best` is always finite here because `doc` is non-empty.
        total += best;
    }
    total
}

/// L2-normalize each token vector, returning a fresh `Vec<Vec<f32>>` suitable for
/// [`max_sim_normalized`].
///
/// A zero-norm token is passed through unchanged (it stays all-zeros, and contributes `0.0`
/// similarity to every pair — consistent with [`cosine`]).
///
/// ```
/// use maxsim::l2_normalize_tokens;
///
/// let tokens = vec![vec![3.0, 4.0]];
/// let n = l2_normalize_tokens(&tokens);
/// let norm: f32 = n[0].iter().map(|x| x * x).sum::<f32>().sqrt();
/// assert!((norm - 1.0).abs() < 1e-6);
/// ```
pub fn l2_normalize_tokens(tokens: &[Vec<f32>]) -> Vec<Vec<f32>> {
    tokens
        .iter()
        .map(|t| {
            let norm = t.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm == 0.0 {
                t.clone()
            } else {
                t.iter().map(|x| x / norm).collect()
            }
        })
        .collect()
}

/// Rank documents by descending MaxSim score against `query` — a tiny late-interaction reranker.
///
/// Returns a `Vec` of `(doc_index, score)` pairs sorted by score, highest first. The
/// `doc_index` is the position of each document in the input `docs` slice, so the caller can map
/// the ranking back to its own corpus. Ties preserve the input order (the sort is stable).
///
/// Each document is itself a sequence of token vectors (`Vec<Vec<f32>>`), mirroring `query`.
///
/// ## Edge cases (never panics)
/// * An empty `docs` slice returns an empty `Vec`.
/// * Documents that are empty or dimension-mismatched simply score `0.0` and sink to the bottom.
///
/// ```
/// use maxsim::rank;
///
/// let query = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
/// let docs = vec![
///     vec![vec![1.0, 0.0]],                  // index 0: covers one query token
///     vec![vec![1.0, 0.0], vec![0.0, 1.0]],  // index 1: covers both
/// ];
/// let ranked = rank(&query, &docs);
/// assert_eq!(ranked[0].0, 1); // best document first
/// assert_eq!(ranked.len(), 2);
/// ```
pub fn rank<'a>(query: &[Vec<f32>], docs: &'a [Vec<Vec<f32>>]) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| (i, max_sim(query, d)))
        .collect();
    // Descending by score; stable sort keeps ties in input order.
    // NaN cannot arise from `max_sim` on finite input, but guard anyway via total-order fallback.
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn cosine_identical_is_one() {
        let v = [0.3, -0.7, 1.2];
        assert!(approx(cosine(&v, &v), 1.0));
    }

    #[test]
    fn cosine_orthogonal_is_zero() {
        assert!(approx(cosine(&[1.0, 0.0], &[0.0, 1.0]), 0.0));
    }

    #[test]
    fn cosine_opposite_is_minus_one() {
        assert!(approx(cosine(&[1.0, 2.0], &[-1.0, -2.0]), -1.0));
    }

    #[test]
    fn cosine_zero_norm_is_zero_no_panic() {
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
    }

    #[test]
    fn cosine_dim_mismatch_is_zero() {
        assert_eq!(cosine(&[1.0, 2.0, 3.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn max_sim_identical_query_doc_is_high() {
        let q = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        // doc == query: every query token matches itself with cosine 1.0.
        let score = max_sim(&q, &q);
        assert!(approx(score, 3.0), "expected ~3.0, got {score}");
    }

    #[test]
    fn max_sim_orthogonal_is_low() {
        let q = vec![vec![1.0, 0.0]];
        let d = vec![vec![0.0, 1.0]];
        assert!(approx(max_sim(&q, &d), 0.0));
    }

    #[test]
    fn max_sim_picks_best_doc_token() {
        // The query token should ignore the orthogonal doc token and lock onto the matching one.
        let q = vec![vec![1.0, 0.0]];
        let d = vec![vec![0.0, 1.0], vec![1.0, 0.0], vec![0.0, -1.0]];
        assert!(approx(max_sim(&q, &d), 1.0));
    }

    #[test]
    fn max_sim_sums_over_query_tokens() {
        // Two query tokens, each finding an exact match → score ~2.0 (a sum, not a mean).
        let q = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let d = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert!(approx(max_sim(&q, &d), 2.0));
    }

    #[test]
    fn max_sim_empty_inputs_are_zero() {
        let q = vec![vec![1.0, 0.0]];
        let d = vec![vec![1.0, 0.0]];
        assert_eq!(max_sim(&[], &d), 0.0);
        assert_eq!(max_sim(&q, &[]), 0.0);
        assert_eq!(max_sim(&[], &[]), 0.0);
    }

    #[test]
    fn normalized_matches_cosine_path() {
        let q = vec![vec![3.0, 4.0], vec![0.0, 2.0], vec![-1.0, 1.0]];
        let d = vec![vec![1.0, 0.0], vec![0.0, 5.0], vec![2.0, 2.0]];
        let qn = l2_normalize_tokens(&q);
        let dn = l2_normalize_tokens(&d);
        assert!(approx(max_sim(&q, &d), max_sim_normalized(&qn, &dn)));
    }

    #[test]
    fn l2_normalize_unit_length() {
        let t = vec![vec![3.0, 4.0], vec![0.0, 0.0]];
        let n = l2_normalize_tokens(&t);
        let len: f32 = n[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(approx(len, 1.0));
        // Zero-norm token passes through unchanged.
        assert_eq!(n[1], vec![0.0, 0.0]);
    }

    #[test]
    fn rank_orders_by_descending_score() {
        let query = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let docs = vec![
            vec![vec![1.0, 0.0]],                 // 0: covers one token → ~1.0
            vec![vec![1.0, 0.0], vec![0.0, 1.0]], // 1: covers both → ~2.0
            vec![vec![0.0, -1.0]],                // 2: anti-correlated → ~0.0 best-case
        ];
        let ranked = rank(&query, &docs);
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].0, 1);
        assert_eq!(ranked[1].0, 0);
        assert_eq!(ranked[2].0, 2);
        // Scores are monotonically non-increasing.
        assert!(ranked[0].1 >= ranked[1].1 && ranked[1].1 >= ranked[2].1);
    }

    #[test]
    fn rank_empty_corpus_is_empty() {
        let query = vec![vec![1.0, 0.0]];
        let docs: Vec<Vec<Vec<f32>>> = Vec::new();
        assert!(rank(&query, &docs).is_empty());
    }

    #[test]
    fn rank_ties_preserve_input_order() {
        let query = vec![vec![1.0, 0.0]];
        let docs = vec![
            vec![vec![1.0, 0.0]], // tie
            vec![vec![1.0, 0.0]], // tie
        ];
        let ranked = rank(&query, &docs);
        assert_eq!(ranked[0].0, 0);
        assert_eq!(ranked[1].0, 1);
    }
}
