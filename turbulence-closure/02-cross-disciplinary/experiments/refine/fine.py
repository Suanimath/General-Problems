"""CPU validation entry point after the mainline GPU transition, see UPDATE.md."""
import refine


if __name__ == "__main__":
    # Keep the original solver source and checkpoint fingerprints unchanged.
    refine.COUNTS = (4000,)
    refine.main()
