//! What a backend's register files are, and the one way to declare them.
//!
//! A leaf module: [`RegisterFile`]'s fields are private to it and its one
//! constructor checks, so a declaration that contradicts itself does not
//! exist for `Pool::mint` or `Leases::new` to trust.

use super::FileId;

/// The allocatable members of each file, by hardware number.
#[derive(Copy, Clone, Debug)]
pub(super) struct Members {
    pub(super) vector: &'static [u8],
    pub(super) general: &'static [u8],
    pub(super) opmask: &'static [u8],
    pub(super) flags: &'static [u8],
}

impl Members {
    pub(super) const EMPTY: Self = Self {
        vector: &[],
        general: &[],
        opmask: &[],
        flags: &[],
    };
}

/// Where the ABI puts the collapse's three arguments, by hardware number:
/// members of `general` the allocator mints and leases like any other.
#[derive(Copy, Clone, Debug)]
pub(super) struct EntryRegisters {
    pub(super) ctx: u8,
    pub(super) out: u8,
    pub(super) pitch: u8,
}

/// What a backend's register files *are*: the allocatable members of each, by
/// hardware number, and where the ABI puts the three arguments. Numbers only;
/// nothing here is a register until `Pool::mint`. It says nothing about what an
/// instruction needs: selection runs first, so the allocator reads that off
/// the function.
///
/// A register outside every list belongs to the platform or the caller:
/// callee-saved registers, the stack pointer (the frame's), `x30`, and Apple's
/// `x18`. None of them is a scratch reservation.
///
/// The calling convention is SysV on x86-64 and AAPCS64 on aarch64, because
/// `executable.rs` builds only for Linux and macOS.
#[derive(Copy, Clone, Debug)]
pub(super) struct RegisterFile {
    members: Members,
    /// Members of [`Self::members`] that belong to the caller's ABI and must
    /// be lazily preserved by `Enter`/`Ret` if written. Empty when every
    /// member is volatile or already preserved unconditionally.
    callee_saved: Members,
    /// The members of `general` the three arguments arrive in. This is initial
    /// ownership, not a reservation: once a parameter is dead or spilled its
    /// register is free.
    entry: EntryRegisters,
    /// Bytes per `Vector` register and per vector frame slot: 16, 32 or 64.
    vector_bytes: u64,
}

const fn contains(members: &[u8], number: u8) -> bool {
    let mut i = 0;
    while i < members.len() {
        if members[i] == number {
            return true;
        }
        i += 1;
    }
    false
}

const fn distinct(members: &[u8]) -> bool {
    let mut i = 0;
    while i < members.len() {
        let (_, rest) = members.split_at(i + 1);
        if contains(rest, members[i]) {
            return false;
        }
        i += 1;
    }
    true
}

const fn fit_mask(members: &[u8]) -> bool {
    let mut i = 0;
    while i < members.len() {
        if members[i] >= 64 {
            return false;
        }
        i += 1;
    }
    true
}

const fn subset(sub: &[u8], sup: &[u8]) -> bool {
    let mut i = 0;
    while i < sub.len() {
        if !contains(sup, sub[i]) {
            return false;
        }
        i += 1;
    }
    true
}

const fn bitmask(members: &[u8]) -> u64 {
    let mut mask = 0u64;
    let mut i = 0;
    while i < members.len() {
        mask |= 1u64 << members[i];
        i += 1;
    }
    mask
}

impl RegisterFile {
    /// The only way to make one, refusing a self-contradictory declaration at
    /// compile time (it is `const`, and a backend declares `FILE` with it): a
    /// file that names a register twice, two flags registers, an entry
    /// register outside `general` or shared by two arguments, a vector
    /// narrower than 16 bytes or not a power of two.
    pub(super) const fn new(members: Members, entry: EntryRegisters, vector_bytes: u64) -> Self {
        assert!(
            distinct(members.vector)
                && distinct(members.general)
                && distinct(members.opmask)
                && distinct(members.flags),
            "a register file names a member twice"
        );
        assert!(members.flags.len() <= 1, "there is one flags register");
        let EntryRegisters { ctx, out, pitch } = entry;
        assert!(
            contains(members.general, ctx)
                && contains(members.general, out)
                && contains(members.general, pitch),
            "an entry argument arrives in a register outside the general file"
        );
        assert!(
            ctx != out && ctx != pitch && out != pitch,
            "two entry arguments arrive in one register"
        );
        assert!(
            fit_mask(members.vector)
                && fit_mask(members.general)
                && fit_mask(members.opmask)
                && fit_mask(members.flags),
            "a register number exceeds the 64-bit register mask"
        );
        assert!(
            vector_bytes >= 16 && vector_bytes.is_power_of_two(),
            "a vector is a power of two bytes, at least 16"
        );
        Self {
            members,
            callee_saved: Members::EMPTY,
            entry,
            vector_bytes,
        }
    }

    /// Declare which members of this file must be lazily preserved by
    /// `Enter`/`Ret` whenever written by an allocation.
    pub(super) const fn with_callee_saved(self, callee_saved: Members) -> Self {
        assert!(
            distinct(callee_saved.vector)
                && distinct(callee_saved.general)
                && distinct(callee_saved.opmask)
                && distinct(callee_saved.flags),
            "a callee-saved list names a member twice"
        );
        assert!(
            subset(callee_saved.vector, self.members.vector)
                && subset(callee_saved.general, self.members.general)
                && subset(callee_saved.opmask, self.members.opmask)
                && subset(callee_saved.flags, self.members.flags),
            "a callee-saved register is not a member of its file"
        );
        assert!(
            callee_saved.flags.is_empty(),
            "flags cannot be callee-saved"
        );
        let EntryRegisters { ctx, out, pitch } = self.entry;
        assert!(
            !contains(callee_saved.general, ctx)
                && !contains(callee_saved.general, out)
                && !contains(callee_saved.general, pitch),
            "an entry argument register cannot be callee-saved"
        );
        Self {
            callee_saved,
            ..self
        }
    }

    /// The numbers of the members of `file`.
    pub(super) const fn members(&self, file: FileId) -> &'static [u8] {
        match file {
            FileId::Vector => self.members.vector,
            FileId::General => self.members.general,
            FileId::Opmask => self.members.opmask,
            FileId::Flags => self.members.flags,
        }
    }

    /// The numbers of the lazily callee-saved members of `file`.
    pub(super) fn callee_saved(&self, file: FileId) -> &'static [u8] {
        match file {
            FileId::Vector => self.callee_saved.vector,
            FileId::General => self.callee_saved.general,
            FileId::Opmask => self.callee_saved.opmask,
            FileId::Flags => self.callee_saved.flags,
        }
    }

    /// Hardware register bitmask of [`Self::callee_saved`] for `file`.
    pub(super) fn callee_saved_mask(&self, file: FileId) -> u64 {
        bitmask(self.callee_saved(file))
    }

    pub(super) fn entry(&self) -> EntryRegisters {
        self.entry
    }

    pub(super) fn vector_bytes(&self) -> u64 {
        self.vector_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID_MEMBERS: Members = Members {
        vector: &[0, 1, 2],
        general: &[0, 1, 2, 3],
        opmask: &[1, 2],
        flags: &[0],
    };
    const VALID_ENTRY: EntryRegisters = EntryRegisters {
        ctx: 0,
        out: 1,
        pitch: 2,
    };

    #[test]
    fn a_file_with_no_contradiction_reports_what_it_was_given() {
        let file = RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 32);
        assert_eq!(file.members(FileId::Vector), VALID_MEMBERS.vector);
        assert_eq!(file.members(FileId::General), VALID_MEMBERS.general);
        assert_eq!(file.members(FileId::Opmask), VALID_MEMBERS.opmask);
        assert_eq!(file.members(FileId::Flags), VALID_MEMBERS.flags);
        assert_eq!(file.entry().ctx, 0);
        assert_eq!(file.entry().out, 1);
        assert_eq!(file.entry().pitch, 2);
        assert_eq!(file.vector_bytes(), 32);
    }

    #[test]
    #[should_panic(expected = "a register file names a member twice")]
    fn a_vector_file_naming_one_register_twice_is_refused() {
        let members = Members {
            vector: &[0, 1, 1],
            ..VALID_MEMBERS
        };
        RegisterFile::new(members, VALID_ENTRY, 32);
    }

    #[test]
    #[should_panic(expected = "a register file names a member twice")]
    fn a_general_file_naming_one_register_twice_is_refused() {
        let members = Members {
            general: &[0, 1, 2, 2],
            ..VALID_MEMBERS
        };
        RegisterFile::new(members, VALID_ENTRY, 32);
    }

    #[test]
    #[should_panic(expected = "a register file names a member twice")]
    fn an_opmask_file_naming_one_register_twice_is_refused() {
        let members = Members {
            opmask: &[1, 1],
            ..VALID_MEMBERS
        };
        RegisterFile::new(members, VALID_ENTRY, 32);
    }

    #[test]
    #[should_panic(expected = "there is one flags register")]
    fn two_flags_registers_are_refused() {
        let members = Members {
            flags: &[0, 1],
            ..VALID_MEMBERS
        };
        RegisterFile::new(members, VALID_ENTRY, 32);
    }

    #[test]
    #[should_panic(expected = "an entry argument arrives in a register outside the general file")]
    fn an_entry_register_outside_the_general_file_is_refused() {
        let entry = EntryRegisters {
            ctx: 9,
            ..VALID_ENTRY
        };
        RegisterFile::new(VALID_MEMBERS, entry, 32);
    }

    #[test]
    #[should_panic(expected = "two entry arguments arrive in one register")]
    fn two_entry_arguments_sharing_one_register_are_refused() {
        let entry = EntryRegisters {
            ctx: 0,
            out: 0,
            pitch: 2,
        };
        RegisterFile::new(VALID_MEMBERS, entry, 32);
    }

    #[test]
    #[should_panic(expected = "a vector is a power of two bytes, at least 16")]
    fn a_vector_narrower_than_sixteen_bytes_is_refused() {
        RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 8);
    }

    #[test]
    #[should_panic(expected = "a vector is a power of two bytes, at least 16")]
    fn a_vector_width_that_is_not_a_power_of_two_is_refused() {
        RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 48);
    }

    #[test]
    fn valid_callee_saved_subset_reports_members_and_mask() {
        let file = RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 16).with_callee_saved(Members {
            vector: &[1, 2],
            general: &[3],
            ..Members::EMPTY
        });
        assert_eq!(file.callee_saved(FileId::Vector), &[1, 2]);
        assert_eq!(file.callee_saved_mask(FileId::Vector), (1 << 1) | (1 << 2));
        assert_eq!(file.callee_saved(FileId::General), &[3]);
        assert_eq!(file.callee_saved_mask(FileId::General), 1 << 3);
        assert_eq!(file.callee_saved_mask(FileId::Opmask), 0);
        assert_eq!(file.callee_saved_mask(FileId::Flags), 0);
    }

    #[test]
    #[should_panic(expected = "a callee-saved register is not a member of its file")]
    fn a_callee_saved_register_outside_its_file_is_refused() {
        RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 16).with_callee_saved(Members {
            vector: &[9],
            ..Members::EMPTY
        });
    }

    #[test]
    #[should_panic(expected = "a callee-saved list names a member twice")]
    fn a_duplicate_callee_saved_register_is_refused() {
        RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 16).with_callee_saved(Members {
            vector: &[1, 1],
            ..Members::EMPTY
        });
    }

    #[test]
    #[should_panic(expected = "an entry argument register cannot be callee-saved")]
    fn an_entry_register_marked_callee_saved_is_refused() {
        RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 16).with_callee_saved(Members {
            general: &[0],
            ..Members::EMPTY
        });
    }

    #[test]
    #[should_panic(expected = "flags cannot be callee-saved")]
    fn flags_marked_callee_saved_are_refused() {
        RegisterFile::new(VALID_MEMBERS, VALID_ENTRY, 16).with_callee_saved(Members {
            flags: &[0],
            ..Members::EMPTY
        });
    }
}
