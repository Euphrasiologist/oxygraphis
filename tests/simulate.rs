use std::process::Command;

fn simulate(calculation: &str, edges: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_oxygraphis"))
        .args([
            "simulate",
            "--parasitenumber",
            "2",
            "--hostnumber",
            "3",
            "--edgecount",
            edges,
            "--nsims",
            "2",
            "--calculation",
            calculation,
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn degree_distribution_counts_isolates_in_each_stratum() {
    let output = simulate("degree-distribution", "1");
    let mut lines = output.lines();
    assert_eq!(lines.next(), Some("simulation\tstratum\tdegree\tcount"));
    // Simulations run in parallel, so compare rows independently of execution order.
    let mut rows: Vec<_> = lines.collect();
    rows.sort_unstable();
    assert_eq!(
        rows,
        [
            "1\tHosts\t0\t2",
            "1\tHosts\t1\t1",
            "1\tParasites\t0\t1",
            "1\tParasites\t1\t1",
            "2\tHosts\t0\t2",
            "2\tHosts\t1\t1",
            "2\tParasites\t0\t1",
            "2\tParasites\t1\t1",
        ]
    );
}

#[test]
fn bivariate_distribution_groups_equal_endpoint_degrees() {
    let output = simulate("bivariate-distribution", "6");
    let mut lines = output.lines();
    assert_eq!(
        lines.next(),
        Some("simulation\tparasite_degree\thost_degree\tcount")
    );
    let mut rows: Vec<_> = lines.collect();
    rows.sort_unstable();
    assert_eq!(rows, ["1\t3\t2\t6", "2\t3\t2\t6"]);
}

#[test]
fn bivariate_distribution_has_no_pairs_without_edges() {
    assert_eq!(
        simulate("bivariate-distribution", "0").trim_end(),
        "simulation\tparasite_degree\thost_degree\tcount"
    );
}
