//! Stage interval checks for `lithora velocity`.

use std::process::Command;

fn velocity(dt: &str) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_lithora"))
        .args([
            "velocity",
            "--plate",
            "801",
            "--lat",
            "12",
            "--lon",
            "45",
            &format!("--dt={dt}"),
        ])
        .output()
        .expect("run lithora");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn rejects_a_zero_or_negative_stage_interval() {
    for dt in ["0", "-1", "-0.5"] {
        let (code, stdout, stderr) = velocity(dt);
        assert_ne!(code, 0, "--dt={dt} succeeded: {stdout}");
        assert!(stderr.contains("--dt"), "--dt={dt} stderr: {stderr}");
    }
}

#[test]
fn keeps_the_default_and_positive_intervals() {
    let (code, stdout, stderr) = velocity("1");
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("\"speed_mm_per_yr\":12.98"), "{stdout}");
    let (code, _, stderr) = velocity("0.5");
    assert_eq!(code, 0, "{stderr}");
}
