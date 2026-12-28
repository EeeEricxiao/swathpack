# Sources and rights

SwathPack’s original source is released under the [MIT license](LICENSE).

## Evaluation inputs

[EuroSAT](https://github.com/phelber/EuroSAT) by Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth. The [multispectral archive](https://zenodo.org/records/7711810) is DOI [10.5281/zenodo.7711810](https://doi.org/10.5281/zenodo.7711810). The authors [license the dataset under MIT](https://github.com/phelber/EuroSAT/blob/master/LICENSE). See their papers [Introducing EuroSAT](https://doi.org/10.1109/IGARSS.2018.8519248) and [EuroSAT, a novel dataset and deep learning benchmark for land use and land cover classification](https://doi.org/10.1109/JSTARS.2019.2918242).

EuroSAT contains modified Copernicus Sentinel data. The original Sentinel information is provided by the European Union. See the [Sentinel data legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice). The upstream tiles do not specify individual acquisition dates. There is no endorsement by the European Union, ESA or the dataset authors.

The archive is a separate download. All training and compression operate on the provided integer rasters without changing the values. A rendered preview may use a display stretch. Such a preview cannot be used to validate reconstruction.
