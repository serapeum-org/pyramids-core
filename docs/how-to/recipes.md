# How-to Recipes

Practical snippets for common tasks with pyramids. They read the sample files of the repository, so they run as they are
from its root.

## Read a GeoTIFF and print stats

```python
from pyramids.dataset import Dataset

ds = Dataset.read_file("examples/data/dem/DEM5km_Rhine_burned_fill.tif")
arr = ds.io.read_array(masked=True)
print(arr.min(), arr.max(), arr.mean())
```

## Convert a raster to ASCII

```python
from pyramids.dataset import Dataset

ds = Dataset.read_file("examples/data/dem/DEM5km_Rhine_burned_fill.tif")
ds.io.to_file("dem.asc")
```

## Crop a raster to a bounding box

```python
from pyramids.dataset import Dataset

ds = Dataset.read_file("examples/data/dem/DEM5km_Rhine_burned_fill.tif")
bbox = (6.8, 50.3, 7.2, 50.6)  # west, south, east, north, in degrees
cropped = ds.spatial.crop(bbox=bbox, epsg=4326)
cropped.io.to_file("dem_cropped.tif")
```

## Read multiple rasters into a datacube

```python
from pyramids.dataset import DatasetCollection

cube = DatasetCollection.from_files("examples/data/geotiff/rhine")
print(cube.time_length, cube.shape)
```

## Zonal statistics with a polygon layer

```python
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

raster = Dataset.read_file("examples/data/acc4000.tif")
polygons = FeatureCollection.read_file("examples/data/coello_polygons.geojson")
table = raster.analysis.zonal_stats(polygons)
print(table.head())
```
