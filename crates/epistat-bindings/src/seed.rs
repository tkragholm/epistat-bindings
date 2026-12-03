//! Seeds named by a slice of a study.
//!
//! A study draws many bootstraps from one root seed. Each bootstrap is named
//! by a slice, a short text such as `primary:outcome:all`, and its seed is a
//! hash of the root seed and the slice. A hash rather than a counter means
//! that adding, removing or reordering bootstraps leaves the seeds of the
//! others unchanged, so a rerun with one more analysis reproduces every
//! number of the run before it.
//!
//! # The rule
//!
//! The seed of slice `s` under root seed `R` for replicate `r` is the first
//! 48 bits of the SHA-256 digest of the UTF-8 text `"{R}|{s}|{r}"`, with `R`
//! and `r` written in decimal, read as a big-endian integer: the first 12
//! hexadecimal digits of the digest. A bootstrap takes the seed of replicate
//! 0 as its base seed, and its replicates draw from that base by
//! `epistat_rng::replicate_seed`.

use sha2::{Digest, Sha256};

/// The seed of `slice` under `root` for `replicate`, in `[0, 2^48)`.
#[must_use]
pub fn slice_seed(root: u64, slice: &str, replicate: u64) -> u64 {
    let digest = Sha256::digest(format!("{root}|{slice}|{replicate}").as_bytes());
    digest[..6]
        .iter()
        .fold(0u64, |seed, &byte| (seed << 8) | u64::from(byte))
}

#[cfg(test)]
mod tests {
    use super::slice_seed;

    #[test]
    fn the_seed_is_the_first_twelve_hex_digits_of_the_digest() {
        // SHA-256 of "1|a|0" begins 7dac2845e3c3.
        let digest = "7dac2845e3c3";
        assert_eq!(
            slice_seed(1, "a", 0),
            u64::from_str_radix(digest, 16).unwrap()
        );
    }

    #[test]
    fn each_part_moves_the_seed() {
        let seed = slice_seed(7, "x", 0);
        assert_ne!(seed, slice_seed(8, "x", 0));
        assert_ne!(seed, slice_seed(7, "y", 0));
        assert_ne!(seed, slice_seed(7, "x", 1));
        assert!(seed < 1 << 48);
    }
}
