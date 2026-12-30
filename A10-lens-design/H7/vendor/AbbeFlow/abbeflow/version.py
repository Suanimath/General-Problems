"""Version and coefficient-convention constants for AbbeFlow."""

ARTIFACT_VERSION = "abbeflow_v1"

# Locked forever - do not change without bumping ARTIFACT_VERSION.
# Matches Optiland's BuchdahlDModel (WAVE_REF=0.5875618, ALPHA=2.5).
COEFF_CONVENTION = {
    "lambda_ref": 0.5875618,  # µm, He d-line
    "alpha": 2.5,
    "order": "[nd,c1,c2,c3]",
    "F_line": 0.4861327,  # µm
    "d_line": 0.5875618,  # µm
    "C_line": 0.6562725,  # µm
}
