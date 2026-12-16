# Thermal preview for flexible satellite panels under sparse sensing and sampled residual damping

**Caglar Uyulan**  
Department of Mechanical Engineering, Faculty of Engineering and Architecture, İzmir Kâtip Çelebi University, İzmir, Türkiye  
caglar.uyulan@ikcu.edu.tr

[Manuscript (PDF)](manuscript/Thermal_Preview_Control.pdf) · [Editable Word article](manuscript/Thermal_Preview_Control.docx) · [English animation](Thermal_Control_EN.mp4) · [Zenodo v3.0.0](https://doi.org/10.5281/zenodo.25286068) · [Reproduction guide](REPRODUCIBILITY.md)

![Sensor locations, actuators and incident radiation](figures/geometry.png)

## What determines the vibration score?

In the simulated eclipse exit, six temperature pairs feed a least-squares reconstruction. The same independently assembled plant sets the equilibrium used to score every controller. With damping enabled, switching feedback from the mean to the spatial reference reduces RMS tip error from 1,508.69 to 26.49 µm. Adding guarded neural preview reduces it to 12.14 µm. A common 0.01 K front-face bias raises that value to 21.35 µm.

![Simulated front-to-back temperature difference and dynamic tip error](figures/spatial.png)

The learned term approximates a finite-preview integral. Exact optimality applies to the nominal unconstrained problem. In the uniform case, frozen forcing gives lower nominal tip RMS than the MLP. Across 320 archived paired parameter cases, the median guarded improvement over feedback is 6.60%. The projected-state inequality can fail with estimation errors.

## Sampling matters

At 6.4 kHz the full residual gain destabilizes the 65-mode linear map. Restricting residual feedback to modes 6–30 at half gain gives a spectral radius below one at 37, 49, 65 and 75 modes for zero or one sample of residual delay. Two samples exceed unity. This conclusion assumes an ideal modal velocity signal.

![Spectral growth rates at different sampling rates and delays](figures/sampling.png)

## Verify the download

Run `python code/verify_package.py` from the extracted directory with Python 3.12. The verification script uses the standard library. See the [guide](REPRODUCIBILITY.md) for simulations and training. The 1080p film uses computed Hermite displacements, front temperatures and voltages. Its labels give the visual exaggeration factors.

All results are numerical. The independent layered check overpredicts a published peak thermal rate. This package contains no flight, hardware or qualification data.

## Attribution and licences

The [earlier archive](https://doi.org/10.5281/zenodo.23126822) supplies the original training split, fitted surrogates and paired parameter cases. Version 3 adds the independent analyses described in the article. The repository retains the history of the earlier release. See [CITATION.cff](CITATION.cff), [MIT code licence](LICENSE_CODE.txt) and [CC BY 4.0 data terms](LICENSE_DATA.md).
