# Sources and rights

SwathPack’s original source is released under the [MIT license](LICENSE).

## Evaluation inputs

[EuroSAT](https://github.com/phelber/EuroSAT) by Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth. The [multispectral archive](https://zenodo.org/records/7711810) is DOI [10.5281/zenodo.7711810](https://doi.org/10.5281/zenodo.7711810). The authors [license the dataset under MIT](https://github.com/phelber/EuroSAT/blob/master/LICENSE). See their papers [Introducing EuroSAT](https://doi.org/10.1109/IGARSS.2018.8519248) and [EuroSAT, a novel dataset and deep learning benchmark for land use and land cover classification](https://doi.org/10.1109/JSTARS.2019.2918242).

EuroSAT contains modified Copernicus Sentinel data. The original Sentinel information is provided by the European Union. See the [Sentinel data legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice). The upstream tiles do not specify individual acquisition dates. There is no endorsement by the European Union, ESA or the dataset authors.

The archive is a separate download. All training and compression operate on the provided integer rasters without changing the values. A rendered preview may use a display stretch. Such a preview cannot be used to validate reconstruction.

## Four EuroSAT demonstration images

The [sample manifest](web/samples/manifest.json) identifies the four validation TIFFs embedded in the offline lab and distributed as compressed streams in `web/samples`. The files recover the original TIFF bytes. They were chosen for visual variety after validation. The results tables cover the entire declared split.

**Contains modified Copernicus Sentinel data 2015–2018.** This is an acquisition window bounded by [the Sentinel-2A launch](https://www.esa.int/media/sentinel-2a-launch-full-replay) and [EuroSAT v1](https://zenodo.org/records/7711097). Exact acquisition years of these individual images are unavailable. The dataset's [MIT license and attribution](web/EuroSAT-LICENSE.txt) apply to these examples. Include that notice and the source attribution when redistributing them.

The inspector uses the [EuroSAT band order](https://docs.torchgeo.org/en/v0.7.2/api/datasets.html#torchgeo.datasets.EuroSAT). The 13th stored plane is B8A. See the [discussion of the ordering](https://github.com/torchgeo/torchgeo/issues/2458). User-provided TIFF channels and raw arrays may have different meanings. No calibration to physical reflectance is performed.

## CloudSEN12 follow-up

The transfer comparison uses [Aybar et al., CloudSEN12+](https://doi.org/10.57760/sciencedb.17702). The [TACO Foundation release](https://huggingface.co/datasets/tacofoundation/cloudsen12/tree/f9490f7de11b4f387f72ef800e73ccbb754711de) of the data and its embedded metadata identify the license as CC0-1.0. The 50 selected Level-1C records have dates from January 2019 through July 2020. Source imagery is a separate, optional download. No image from that first transfer panel is bundled.

The derived experimental TIFFs **contain modified Copernicus Sentinel data 2019–2020**. Credit the European Union and preserve the applicable [Sentinel data notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) when using the imagery.

The [Grid study](grid/study/selection.md) uses 495 different locations from the same pinned source. Its [two demonstration crops](web/samples/grid.json) are centered 256 × 256 windows from **validation** acquisitions ROI_00295 (4 December 2019) and ROI_07822 (5 August 2019). Both are included in the lab. Only the first is included in the command-line archive. They were chosen to show different textures and tile boundaries. Channel order is changed to the EuroSAT convention, the original container is replaced by a minimal TIFF header and no sample value is changed. Contains modified Copernicus Sentinel data 2019. Source information provided by the European Union.

## Other software

The command-line encoder, decoder and WebAssembly codec use Rust's standard library and the source in this project. Optional Python packages for training and comparative measurements are separate installations. The CCSDS comparator uses [Joshua Dare-Cullen's implementation](https://github.com/joshuadarecullen/CCSDS-HSI-Compression/tree/813e52364a3f094a44bbf543c9365ba5dcdb4de2). No external codec installation is required to read a SwathPack file.

Distributed binaries and the WebAssembly module use the Rust standard library. See the [MIT notice](web/Rust-LICENSE-MIT.txt) and [Rust 1.91.1 standard library notices](https://doc.rust-lang.org/1.91.1/COPYRIGHT-library.html). The trained SWN1 and SWN2 models are included under this project's MIT license.
