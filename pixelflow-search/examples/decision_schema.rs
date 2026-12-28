//! Export the matrix labels for offline training and audit tools.
use pixelflow_search::egraph::decision::{DecisionSchema, SearchModel, budget};

fn main() {
    // A shared Cargo target can still hold an exporter from a different
    // worktree. Refuse to label a run with that checkout's registry.
    if let Some(root) = std::env::var_os("CARGO_MANIFEST_DIR") {
        assert_eq!(
            std::fs::canonicalize(root).expect("active search crate"),
            std::fs::canonicalize(env!("CARGO_MANIFEST_DIR")).expect("exporter source crate"),
            "stale decision_schema executable, rebuild for this checkout"
        );
    }
    println!("since\tmatrix_row\tcolumn\tbudget");
    for (row, column) in SearchModel::production().coefficients().into_keys() {
        let since = DecisionSchema::ALL
            .iter()
            .find(|s| s.includes(row))
            .expect("unversioned matrix row");
        println!("{}\t{row}\t{column}\t{}", since.version(), budget(row));
    }
}
