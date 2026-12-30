# Wide-angle GPU independent audit

The W6 audit is a separate implementation for the Optiland v2.1.0 wide-angle target. Its output is diagnostic. The frozen original judge uses CPU numerical code and is outside this GPU-only run.

## Inputs and launch

Run from Optiland-WideAngle inside the project GPUQ wrapper. Only the coordinating session schedules jobs. The script arguments below follow the Python interpreter in a guarded allocation.

- `w6audit.py models/s4w5KWraw.optiland.json --pilot -o runs/w6audit_pilot.json` checks the 256 pupil and mechanical/ray bundle. The pilot emits no dual-grid pass flag.
- `w6audit.py models/s4ash.optiland.json --dense --fft-check --compare models/s4ash.report.json -o runs/w6audit_ash.json` cross-checks an archived judge record.
- `w6audit.py runs/w5_KWp3.json --dense --fft-check --compare runs/w5_KWp3_check.json -o runs/w6audit_kraw.json` exercises material verification, geometry conversion, JSON round trip and both propagation methods.
- `w6audit.py runs/<state>.json --dense --fft-check --compare runs/w5_KWp3_check.json --export models/<name>.optiland.json -o runs/w6audit_<name>.json` exports a new candidate only if both pupils and the fine distortion check pass. Existing files are protected.

Input Optiland prescriptions require fixed circular apertures at every physical interface, a float-by-stop diameter and the supported centered spherical/plane convention. The reader enforces the local catalog lookup from glass.json and runs/bulk_power.json, with excluded.json removed. It uses the catalog identity for the actual index and bulk attenuation. It does not infer a missing glass or aperture.

The optional physical format uses the eight glass names, three-line indices and intensity attenuation coefficients in `glass`, `ns`, `al`, plus the first 33 entries of `phys` (16 curvatures, 16 spacings, stop radius). The E3 back face and E4 front face must be the same interface with zero axial separation. CUDA computes the radius reciprocals, vertex locations and fixed apertures. Non-stop clear radii use 1.00001 times the largest traced footprint plus 0.000120 mm. The diameter at the cemented stop is kept exactly. Lens bytes are parsed back before the two-grid audit. Planes and the object at infinity use Optiland's Infinity convention.

## Optical checks

All optical arithmetic, geometric comparisons and reductions are compiled for CUDA FP64 without fast math or fused multiply-add contraction. The host only reads and writes files, checks supported format, schedules kernels and transfers arrays. CUDA batches are paced by o6host and the parent guard.

The tracer intersects the vertex-connected cap and refracts unit direction vectors by vector Snell's law. Two analytic tangents pass through each intersection and refraction for the two-coordinate aiming solve. Signed optical path includes the incident plane-wave phase, the true bulk path and propagation to the common submitted sensor. Each spectral amplitude uses the exponential of minus one half the accumulated intensity optical depth. No field or wavelength receives a separate focus adjustment.

The default verification bundle uses all three colours, integer fields 0 through 30 degrees, 16 Gauss rings in squared stop radius, 64 azimuths, a chief ray and 256 spokes at 0.999999 radius. Dense mode additionally includes every half degree, 32 by 128 nodes and 720 spokes on the full rim. The d-line chief distortion scan uses a 0.01-degree grid in both modes. This is finite sampling. Aperture margin, vertex-cap residual, walk, incident and transmitted angle cosines and minimum intensity include the actual diffraction pupil rays. The report also includes common cemented radii, all-pair mechanical separation and the sensor edge gap.

At each of four scored fields the audit launches the complete 256 and 512 disks for F, d and C. A discrete linear pupil autocorrelation evaluates the neighboring lags at 20 cycles/mm. Zero padding in the independent FFT check prevents circular wraparound. Complex interpolation, physical grating orientation and the chief offset from d are applied before equal-energy colour combination. Order is tangential then sagittal at 0, 10, 20 and 30 degrees. For each colour the scalar throughput diagnostic is pupil mean bulk intensity. The reported minimum is over 12 such means.

With `--fft-check`, GPU cuFFT computes the double-complex 1024 and 2048 padded transforms, PSF intensity and a second forward transform. It independently interpolates and registers spectral OTFs. It shares the traced pupil with the direct overlap method. Disagreement of 1e-11 or larger in a complex OTF, combined MTF or mean throughput prevents a pass. This threshold is an internal consistency check. The competition convergence threshold is 0.005 for each combined MTF across the two pupils.

For each direction the reported score contributions telescope. Let V be the mean amplitude-only autocorrelation, U the mean monochromatic OTF magnitude, and M the magnitude of the registered complex sum. Then the three terms are

- amplitude overlap loss, (1−V)² / 8
- monochromatic phase loss, [(1−U)² − (1−V)²] / 8
- chromatic registration loss, [(1−M)² − (1−U)²] / 8

These describe a fixed traced pupil. The first two counterfactual scores are conditional diagnostics and do not establish attainable designs or a global bound. Failed or clipped bundles suppress both score records. A valid optical diagnostic can still fail a mechanical constraint. The independent pass flag is never an official eligibility decision.

The separate weighted decomposition follows W5. It splits the contrast deficit 1−M into the boundary part of the shifted pupil overlap, the variation of amplitude within the overlap, the monochromatic phase contribution and the colour registration contribution. Each is multiplied by (1−M)/8 and summed. The amplitude-variation term uses the interpolated half sum of squared amplitude differences across the overlap divided by pupil energy. The boundary term is the remaining 1−V after subtracting that variation. It describes finite support at a nonzero OTF shift and is present in a perfectly clear lens. The uniform-pupil diagnostic holds the physical frequency lags fixed and sets all amplitudes and phases equal.
