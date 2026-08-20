# Needed from Meghna

## Figure 1

- Panel A: publication-resolution AOI basemap or vector map source for the exact 3 x 3 km North Potomac AOI, including the intended projection, AOI boundary, and any preferred cartographic styling. Preferred format: GeoTIFF plus projection metadata, or GeoPackage/Shapefile with a licensed basemap export.
- Panel B: high-resolution imagery for the selected representative PSU at the same coordinate reference system, sufficient to overlay its 10 x 10 SSU grid and reference labels. Preferred format: georeferenced GeoTIFF.
- Panel C: GLOBE Observer photograph point table with latitude, longitude, photograph identifier, and local photograph filenames. Preferred formats: CSV plus JPG files.

## Figure 2

- Panels A-D: matched Landsat images for 1994, 1997, 2004, and 2025, clipped to the identical 3 x 3 km AOI, north-up in one projection, using the same SWIR1/NIR/green visualization and identical stretch. Preferred format: four georeferenced GeoTIFFs or four lossless PNG/TIFF exports with documented stretch.
- Panels E-F: annual AOI statistics with columns `year`, `NDVI`, and `NBR`, including missing years explicitly. Preferred format: CSV.
- Panel G: annual LCMS class percentages with at least `year`, developed/built percentage, and forest/tree percentage, plus definitions for every included class. Preferred format: CSV.
- The historical files must support one consistent 1994/1997/2004/2025 chronology. No `historical_data_audit.csv` was created because no historical numerical export exists locally.

## Figure 3

- Choose one SSU from each candidate type in `outputs/final_figure_data/figure3_candidate_ssus.csv`.
- For each selected SSU, provide a high-resolution aerial image centered on the focal coordinate and the corresponding WorldCover pixel/context image. Use a consistent scale, orientation, and extent across examples. Preferred format: georeferenced GeoTIFF or lossless PNG/TIFF with extent metadata.
- Optional GLOBE photographs should be provided only when their coordinates and view genuinely correspond to the chosen example.
