// ============================================================================
// Multi-City GEE Feature Stack Export
// ============================================================================
//
// PURPOSE:
//   This script runs in the Google Earth Engine (GEE) Code Editor
//   (https://code.earthengine.google.com). It exports a 4-band raster
//   (LST, NDVI, NDWI, NDBI) for each of 5 Indian cities to Google Drive.
//
// CITIES COVERED:
//   Kolkata, Udaipur, Ahmedabad, Bangalore, Lucknow
//   (Mumbai and Delhi were processed in earlier runs and are excluded.)
//
// HOW TO USE:
//   1. Paste this entire script into the GEE Code Editor.
//   2. Click "Run".
//   3. Open the "Tasks" tab on the right-hand panel.
//   4. Click "Run" next to each export task to start it.
//   5. Exported GeoTIFFs will appear in your Google Drive under
//      the folder "GEE_Exports".
//
// BAND ORDER IN OUTPUT: LST (°C), NDVI, NDWI, NDBI
//
// NOTE: This script uses `ee` as a global — do NOT add any npm/node
//       require() statements. The GEE browser IDE provides `ee` natively.
// ============================================================================


// ---------------------------------------------------------------------------
// 1. CITY CONFIGURATION
// ---------------------------------------------------------------------------
// Each entry holds the bounding box [west, south, east, north],
// the UTM EPSG code for the region, and the hot-season date window
// used for both Sentinel-2 and Landsat 8 queries.

var cities = [
  {
    name: 'Kolkata',
    bbox: [88.20, 22.40, 88.55, 22.70],
    epsg: 'EPSG:32645',
    startDate: '2025-03-15',
    endDate:   '2025-05-31'
  },
  {
    name: 'Udaipur',
    bbox: [73.60, 24.50, 73.85, 24.70],
    epsg: 'EPSG:32643',
    startDate: '2025-04-01',
    endDate:   '2025-06-15'
  },
  {
    name: 'Ahmedabad',
    bbox: [72.45, 22.90, 72.70, 23.15],
    epsg: 'EPSG:32643',
    startDate: '2025-04-01',
    endDate:   '2025-05-31'
  },
  {
    name: 'Bangalore',
    bbox: [77.45, 12.85, 77.75, 13.10],
    epsg: 'EPSG:32643',
    startDate: '2025-03-01',
    endDate:   '2025-05-15'
  },
  {
    name: 'Lucknow',
    bbox: [80.85, 26.75, 81.05, 26.95],
    epsg: 'EPSG:32644',
    startDate: '2025-04-15',
    endDate:   '2025-06-15'
  }
];


// ---------------------------------------------------------------------------
// 2. CLOUD MASKING FUNCTION (Sentinel-2 QA60)
// ---------------------------------------------------------------------------
// Bits 10 and 11 of the QA60 band flag opaque and cirrus clouds respectively.

function maskS2Clouds(image) {
  var qa = image.select('QA60');
  // Bits 10 = opaque clouds, 11 = cirrus clouds
  var cloudBitMask  = 1 << 10;
  var cirrusBitMask = 1 << 11;
  // Keep pixels where BOTH cloud bits are zero (clear sky)
  var mask = qa.bitwiseAnd(cloudBitMask).eq(0)
               .and(qa.bitwiseAnd(cirrusBitMask).eq(0));
  return image.updateMask(mask);
}


// ---------------------------------------------------------------------------
// 3. MAIN EXPORT FUNCTION
// ---------------------------------------------------------------------------
// Parameterized function that processes one city at a time.

function exportCityStack(cityConfig) {
  var cityName  = cityConfig.name;
  var bbox      = cityConfig.bbox;
  var epsg      = cityConfig.epsg;
  var startDate = cityConfig.startDate;
  var endDate   = cityConfig.endDate;

  print('============================================');
  print('Processing: ' + cityName);
  print('============================================');

  // --- 3a. Create bounding-box geometry ---
  var geometry = ee.Geometry.Rectangle(bbox);

  // -----------------------------------------------------------------------
  // 3b–3d. SENTINEL-2: spectral indices (NDVI, NDWI, NDBI)
  // -----------------------------------------------------------------------
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(startDate, endDate)
    .filterBounds(geometry)
    .map(maskS2Clouds);                   // cloud-mask every scene

  // Sanity check: how many S2 scenes survived filtering?
  var s2Count = s2.size();
  print(cityName + ' — Sentinel-2 scenes found:', s2Count);
  // GEE evaluates lazily; getInfo() would block, so we rely on print().
  // If 0 scenes, the median composite will be empty (masked).
  s2Count.evaluate(function(count) {
    if (count === 0) {
      print('⚠️  WARNING: ' + cityName + ' has 0 Sentinel-2 images! '
            + 'Check date range or cloud cover.');
    }
  });

  // Median composite of all cloud-free pixels
  var s2Median = s2.median();

  // Spectral indices using Sentinel-2 band names
  var ndvi = s2Median.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndwi = s2Median.normalizedDifference(['B3', 'B8']).rename('NDWI');
  // NDBI = (SWIR1 – Red-edge) / (SWIR1 + Red-edge) → (B11 – B5)/(B11 + B5)
  var ndbi = s2Median.normalizedDifference(['B11', 'B5']).rename('NDBI');

  // -----------------------------------------------------------------------
  // 3e–3g. LANDSAT 8: Land Surface Temperature (LST)
  // -----------------------------------------------------------------------
  var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterDate(startDate, endDate)
    .filterBounds(geometry);

  // Sanity check: how many Landsat 8 scenes?
  var l8Count = l8.size();
  print(cityName + ' — Landsat 8 scenes found:', l8Count);
  l8Count.evaluate(function(count) {
    if (count === 0) {
      print('⚠️  WARNING: ' + cityName + ' has 0 Landsat 8 images! '
            + 'Check date range or cloud cover.');
    }
  });

  // Apply Collection 2 scale factor & offset to ST_B10, then K → °C
  var lst = l8.map(function(img) {
    var thermal = img.select('ST_B10')
      .multiply(0.00341802)
      .add(149.0)
      .subtract(273.15)   // Kelvin → Celsius
      .rename('LST');
    return thermal;
  }).median();             // median LST across the date range

  // -----------------------------------------------------------------------
  // 3h–3i. STACK ALL BANDS (Float32) — band order: LST, NDVI, NDWI, NDBI
  // -----------------------------------------------------------------------
  // CRITICAL: cast every band to Float32 to prevent Float64/Float32 mismatch
  // errors that can cause silent export failures.
  var stack = lst.toFloat()
    .addBands(ndvi.toFloat())
    .addBands(ndwi.toFloat())
    .addBands(ndbi.toFloat());

  print(cityName + ' — Stack band names:', stack.bandNames());

  // -----------------------------------------------------------------------
  // 3j–3k. EXPORT TO GOOGLE DRIVE
  // -----------------------------------------------------------------------
  Export.image.toDrive({
    image:          stack,
    description:    cityName + '_feature_stack_2025',
    folder:         'GEE_Exports',
    fileNamePrefix: cityName.toLowerCase() + '_feature_stack_2025',
    region:         geometry,
    scale:          30,
    crs:            epsg,          // UTM projection from city config
    maxPixels:      1e10
  });

  print(cityName + ' — Export task created. Start it from the Tasks tab.');

  // =====================================================================
  // 4. CITY-LEVEL CONTEXT VALUES (printed to console for Stage 5 use)
  // =====================================================================

  // --- 4a. Mean SRTM Elevation ---
  var srtm = ee.Image('USGS/SRTMGL1_003').select('elevation');
  var meanElev = srtm.reduceRegion({
    reducer:  ee.Reducer.mean(),
    geometry: geometry,
    scale:    30,
    maxPixels: 1e9
  });
  print(cityName + ' — Mean SRTM elevation (m):', meanElev.get('elevation'));

  // --- 4b. Mean ERA5 Wind Speed during the city's own hot season ---
  var era5 = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
    .filterDate(startDate, endDate)     // city-specific date window
    .select(['u_component_of_wind_10m', 'v_component_of_wind_10m']);

  // Wind speed = sqrt(u² + v²), then mean over space and time
  var windSpeed = era5.map(function(img) {
    var u = img.select('u_component_of_wind_10m');
    var v = img.select('v_component_of_wind_10m');
    return u.pow(2).add(v.pow(2)).sqrt().rename('wind_speed_10m');
  }).mean();   // temporal mean across selected months

  var meanWind = windSpeed.reduceRegion({
    reducer:  ee.Reducer.mean(),
    geometry: geometry,
    scale:    11132,         // ERA5-Land native ~11 km
    maxPixels: 1e9
  });
  print(cityName + ' — Mean ERA5 wind speed (m/s):', meanWind.get('wind_speed_10m'));
}


// ---------------------------------------------------------------------------
// 5. LOOP OVER ALL CITIES
// ---------------------------------------------------------------------------
// GEE Code Editor JS supports standard for-loops.

for (var i = 0; i < cities.length; i++) {
  exportCityStack(cities[i]);
}

print('============================================');
print('All export tasks created.');
print('Open the Tasks tab ➜ click Run on each task.');
print('============================================');
