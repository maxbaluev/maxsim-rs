//! A tiny end-to-end late-interaction reranking demo.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example rerank
//! ```
//!
//! We hand-build a few toy multi-vector "documents" in a 3-dimensional embedding space whose
//! axes you can read as concepts — axis 0 = "rust", axis 1 = "retrieval", axis 2 = "vision" —
//! then score a two-token query against each document with MaxSim and print the ranking.

use maxsim::{max_sim, rank};

fn main() {
    // Query: "rust retrieval" → one token leaning on axis 0, one on axis 1.
    let query = vec![
        vec![0.9, 0.1, 0.0], // ~"rust"
        vec![0.1, 0.9, 0.0], // ~"retrieval"
    ];

    // Toy corpus: each document is a sequence of per-token embeddings.
    let docs = vec![
        // 0: about rust + retrieval — should win (covers both query tokens).
        vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.2, 0.2, 0.0]],
        // 1: about vision only — should lose (covers neither well).
        vec![vec![0.0, 0.0, 1.0], vec![0.0, 0.1, 0.9]],
        // 2: about retrieval only — partial coverage.
        vec![vec![0.0, 1.0, 0.0], vec![0.1, 0.8, 0.1]],
        // 3: about rust only — partial coverage.
        vec![vec![1.0, 0.0, 0.0], vec![0.9, 0.0, 0.1]],
    ];

    let labels = ["rust + retrieval", "vision", "retrieval", "rust"];

    println!("Late-interaction (MaxSim) reranking of {} documents\n", docs.len());
    println!("Per-document MaxSim scores:");
    for (i, doc) in docs.iter().enumerate() {
        println!("  doc {i} ({:<16}) score = {:.4}", labels[i], max_sim(&query, doc));
    }

    let ranking = rank(&query, &docs);
    println!("\nRanking (best first):");
    for (place, (idx, score)) in ranking.iter().enumerate() {
        println!("  {}. doc {idx} ({:<16}) score = {:.4}", place + 1, labels[*idx], score);
    }

    let best = ranking[0].0;
    println!("\nTop hit: doc {best} -> \"{}\"", labels[best]);
}
