// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Where unit tests find the packaged systems directory and the op-latency tables.
//!
//! Operation tables are no longer in the repository. `AISIM_SYSTEMS_PATH` names a composed
//! root (specs plus the pinned op-latency data; build one with
//! `python -c "from aisim_core.data.default_systems import default_systems_path as p; print(p())"`).
//! System spec YAML files always come from the packaged in-tree directory.

use std::path::PathBuf;

use crate::perfmodel::common::systems_env;

fn in_tree() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/aisim/src/aisim_core/systems")
}

/// `relative` is `""` (the systems root), `data/...` (operation tables) or a top-level spec file.
pub(crate) fn path(relative: &str) -> PathBuf {
    let is_data = relative.is_empty() || relative == "data" || relative.starts_with("data/");
    let root = if is_data {
        match systems_env::systems_path_from_env().unwrap_or_else(|error| panic!("{error}")) {
            Some(found) => {
                if found.deprecated_name {
                    systems_env::warn_deprecated_name_on_stderr();
                }
                PathBuf::from(found.root)
            }
            None => in_tree(),
        }
    } else {
        in_tree()
    };
    if relative.is_empty() {
        root
    } else {
        root.join(relative)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deprecated_root_supplies_data_and_warns_once() {
        const CHILD: &str = "AISIM_TEST_DEPRECATED_ROOT_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(path(""), PathBuf::from("/old-root"));
            assert_eq!(
                path("data/example.parquet"),
                PathBuf::from("/old-root/data/example.parquet")
            );
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "test_systems::tests::deprecated_root_supplies_data_and_warns_once",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove(systems_env::SYSTEMS_PATH_ENV)
            .env(systems_env::DEPRECATED_SYSTEMS_PATH_ENV, "/old-root")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
        assert!(stderr.contains(systems_env::DEPRECATED_SYSTEMS_PATH_ENV));
        assert!(stderr.contains(systems_env::SYSTEMS_PATH_ENV));
    }

    #[test]
    fn packaged_specs_ignore_conflicting_environment() {
        const CHILD: &str = "AISIM_TEST_SYSTEMS_PATH_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(path("b200_sxm.yaml"), in_tree().join("b200_sxm.yaml"));
            for relative in ["", "data", "data/example.parquet"] {
                assert!(std::panic::catch_unwind(|| path(relative)).is_err());
            }
            return;
        }
        // Isolate environment mutation from every other test in this process.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "test_systems::tests::packaged_specs_ignore_conflicting_environment",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env(systems_env::SYSTEMS_PATH_ENV, "/new-root")
            .env(systems_env::DEPRECATED_SYSTEMS_PATH_ENV, "/old-root")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
    }
}
