//! Coordinate checks through the `lithora` binary.

use std::process::Command;

fn lithora(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_lithora"))
        .args(args)
        .output()
        .expect("run lithora");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn rejects_non_finite_and_out_of_range_coordinates() {
    let cases: [&[&str]; 8] = [
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat",
            "nan",
            "--lon",
            "45",
            "--age",
            "5",
        ],
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat",
            "inf",
            "--lon",
            "45",
            "--age",
            "5",
        ],
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat",
            "12",
            "--lon",
            "inf",
            "--age",
            "5",
        ],
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat",
            "95",
            "--lon",
            "45",
            "--age",
            "50",
        ],
        &["velocity", "--plate", "801", "--lat", "nan", "--lon", "45"],
        &["velocity", "--plate", "801", "--lat", "91", "--lon", "45"],
        &[
            "motion-path",
            "--plate",
            "801",
            "--lat",
            "12",
            "--lon",
            "nan",
        ],
        &[
            "motion-path",
            "--plate",
            "801",
            "--lat=-90.5",
            "--lon",
            "45",
        ],
    ];
    for args in cases {
        let (code, stdout, stderr) = lithora(args);
        assert_ne!(code, 0, "{args:?} succeeded: {stdout}");
        assert!(!stdout.contains("null"), "{args:?} printed nulls: {stdout}");
        assert!(
            stderr.contains("finite") || stderr.contains("outside [-90, 90]"),
            "{args:?} stderr: {stderr}"
        );
    }
}

#[test]
fn accepts_poles_and_wrapped_longitudes() {
    let cases: [&[&str]; 4] = [
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat",
            "90",
            "--lon",
            "45",
            "--age",
            "5",
        ],
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat=-90",
            "--lon",
            "45",
            "--age",
            "5",
        ],
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat",
            "12",
            "--lon",
            "400",
            "--age",
            "50",
        ],
        &[
            "reconstruct",
            "--plate",
            "801",
            "--lat",
            "12",
            "--lon",
            "45",
            "--age",
            "50",
        ],
    ];
    for args in cases {
        let (code, stdout, stderr) = lithora(args);
        assert_eq!(code, 0, "{args:?} failed: {stderr}");
        assert!(stdout.contains("reconstructed"), "{stdout}");
    }
}
