// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The data root named by the environment.
//!
//! `AISIM_SYSTEMS_PATH` names a `systems/` root. `AICONFIGURATOR_SYSTEMS_PATH` is the name it
//! replaced: AISim 0.16 is the last release that reads it. The rule is the one of the Python
//! readers (`aisim_core.sdk.systems_env`): the new name is read first, the old name alone still
//! supplies the root, and two names with different values are an error, never a silent choice.

use std::ffi::OsString;
use std::sync::Once;

pub(crate) const SYSTEMS_PATH_ENV: &str = "AISIM_SYSTEMS_PATH";
pub(crate) const DEPRECATED_SYSTEMS_PATH_ENV: &str = "AICONFIGURATOR_SYSTEMS_PATH";

/// A root the environment names, and whether only the deprecated name supplied it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct EnvSystemsPath {
    pub(crate) root: OsString,
    pub(crate) deprecated_name: bool,
}

/// The root the process environment names, `None` when neither name is set.
pub(crate) fn systems_path_from_env() -> Result<Option<EnvSystemsPath>, String> {
    select(
        std::env::var_os(SYSTEMS_PATH_ENV),
        std::env::var_os(DEPRECATED_SYSTEMS_PATH_ENV),
    )
}

fn select(new: Option<OsString>, old: Option<OsString>) -> Result<Option<EnvSystemsPath>, String> {
    match (new, old) {
        (Some(new), Some(old)) if new != old => Err(format!(
            "{SYSTEMS_PATH_ENV} ({new:?}) and the deprecated {DEPRECATED_SYSTEMS_PATH_ENV} \
             ({old:?}) name different data roots; unset {DEPRECATED_SYSTEMS_PATH_ENV}"
        )),
        (Some(root), _) => Ok(Some(EnvSystemsPath {
            root,
            deprecated_name: false,
        })),
        (None, Some(root)) => Ok(Some(EnvSystemsPath {
            root,
            deprecated_name: true,
        })),
        (None, None) => Ok(None),
    }
}

/// Say once per process, on stderr, that the deprecated name was read. For readers without the
/// Python helper, which otherwise owns the warning.
pub(crate) fn warn_deprecated_name_on_stderr() {
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "warning: {DEPRECATED_SYSTEMS_PATH_ENV} is deprecated: AISim 0.16 is the last \
             release that reads it; set {SYSTEMS_PATH_ENV} instead"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(text: &str) -> Option<OsString> {
        Some(OsString::from(text))
    }

    fn found(root: &str, deprecated_name: bool) -> Option<EnvSystemsPath> {
        Some(EnvSystemsPath {
            root: OsString::from(root),
            deprecated_name,
        })
    }

    #[test]
    fn neither_name_gives_no_root() {
        assert_eq!(select(None, None), Ok(None));
    }

    #[test]
    fn the_new_name_supplies_the_root() {
        assert_eq!(select(value("/new"), None), Ok(found("/new", false)));
    }

    #[test]
    fn the_old_name_alone_supplies_the_root_and_is_reported_as_deprecated() {
        assert_eq!(select(None, value("/old")), Ok(found("/old", true)));
    }

    #[test]
    fn both_names_with_one_value_are_the_new_name() {
        assert_eq!(
            select(value("/same"), value("/same")),
            Ok(found("/same", false))
        );
    }

    #[test]
    fn both_names_with_different_values_are_an_error_that_names_both() {
        let message = select(value("/new"), value("/old")).unwrap_err();
        for part in [
            SYSTEMS_PATH_ENV,
            DEPRECATED_SYSTEMS_PATH_ENV,
            "\"/new\"",
            "\"/old\"",
        ] {
            assert!(message.contains(part), "{message}");
        }
        // An empty value is a set value: it is never replaced by the other name.
        assert!(select(value(""), value("/old")).is_err());
        assert!(select(value("/new"), value("")).is_err());
    }
}
