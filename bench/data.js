window.BENCHMARK_DATA = {
  "lastUpdate": 1798254439143,
  "repoUrl": "https://github.com/serapeum-org/pyramids-core",
  "entries": {
    "Benchmark": [
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "id": "cada522c9308b402107cdb4952b7e3b3d6aeced0",
          "message": "docs(benchmarks): reflow the track-step comment and mark the abbreviated command\n\nRound-2 review nits, comment/doc only (no runtime change; YAML still parses as a\n5-step job with permissions: contents: write).\n\n- N1: the L3 edit left \"When a benchmark\" dangling at a line end, splitting the\n  regression sentence mid-clause. Reflow so it starts on its own comment line.\n- N2: the `benchmark` pixi task is actually\n  `pytest benchmarks --benchmark-only --benchmark-columns=min,median,mean,stddev,rounds`,\n  so the shorthand `pytest benchmarks --benchmark-only` in benchmarks.yml and\n  docs/how-to/testing.md is not the literal command. Append \"…\" to mark it\n  abbreviated (the omitted flag is display-only column formatting).\n\nCorrection to commit 5abd3ef367 (round-1 M1), whose embedded grep proof\nunder-counted: the real pin tally is 8 occurrences of\n961524686fb512c05ca8e4c7bfe81ba68eef4dda across 6 files — benchmarks.yml (1),\ntests.yml (2), lint.yml (2), pip-audit.yml (1), github-pages-mkdocs.yml (1),\npure-wheel-test.yml (1) — i.e. 7 others + benchmarks, not \"5 → 6\". The shipped\npin is correct and uniform; recorded here (the pushed message is not amended, per\nthe no-force-push rule) so a future repo-wide SHA sweep covers all 6 files.",
          "timestamp": "2026-11-16T13:55:41Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/cada522c9308b402107cdb4952b7e3b3d6aeced0"
        },
        "date": 1794839038403,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2819.78645572845,
            "unit": "iter/sec",
            "range": "stddev: 0.000028787186826392597",
            "extra": "mean: 354.63678391974713 usec\nrounds: 398"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 27.534738128506127,
            "unit": "iter/sec",
            "range": "stddev: 0.004129556760007528",
            "extra": "mean: 36.31775959999857 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 36.384354958462986,
            "unit": "iter/sec",
            "range": "stddev: 0.0009063000327696618",
            "extra": "mean: 27.48434048484898 msec\nrounds: 33"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.941500442256067,
            "unit": "iter/sec",
            "range": "stddev: 0.00159312915501557",
            "extra": "mean: 339.96255299999945 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 4.820890664023946,
            "unit": "iter/sec",
            "range": "stddev: 0.003087841494947013",
            "extra": "mean: 207.4305496000008 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 102.35551338957647,
            "unit": "iter/sec",
            "range": "stddev: 0.0006722860308747157",
            "extra": "mean: 9.769869417721434 msec\nrounds: 79"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.3895308022217203,
            "unit": "iter/sec",
            "range": "stddev: 0.06858377889715919",
            "extra": "mean: 418.49219899999923 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.5797494589633394,
            "unit": "iter/sec",
            "range": "stddev: 0.06818299840913666",
            "extra": "mean: 387.63454199999927 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.543422259544326,
            "unit": "iter/sec",
            "range": "stddev: 0.003536828756263049",
            "extra": "mean: 647.9108318000002 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.489563148021299,
            "unit": "iter/sec",
            "range": "stddev: 0.0038035992621062815",
            "extra": "mean: 117.79169111111149 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 90.53103164444214,
            "unit": "iter/sec",
            "range": "stddev: 0.0008886536089689364",
            "extra": "mean: 11.045936203703825 msec\nrounds: 54"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 39.784328220613766,
            "unit": "iter/sec",
            "range": "stddev: 0.0015669228432805989",
            "extra": "mean: 25.135525588235573 msec\nrounds: 17"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 64.3127644641347,
            "unit": "iter/sec",
            "range": "stddev: 0.0014682866418520282",
            "extra": "mean: 15.54901283333373 msec\nrounds: 66"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 57.01082466869508,
            "unit": "iter/sec",
            "range": "stddev: 0.0006895827965321245",
            "extra": "mean: 17.540528589285692 msec\nrounds: 56"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 344.3111509505324,
            "unit": "iter/sec",
            "range": "stddev: 0.0002378688589063922",
            "extra": "mean: 2.9043497349398106 msec\nrounds: 249"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 178.94939783494988,
            "unit": "iter/sec",
            "range": "stddev: 0.00043781906214401025",
            "extra": "mean: 5.5881719195407875 msec\nrounds: 87"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 779.9061478143765,
            "unit": "iter/sec",
            "range": "stddev: 0.00023573195194758932",
            "extra": "mean: 1.2822055612748002 msec\nrounds: 408"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 455.75600778943056,
            "unit": "iter/sec",
            "range": "stddev: 0.00011276776328366482",
            "extra": "mean: 2.1941564848488455 msec\nrounds: 231"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6242.987477608808,
            "unit": "iter/sec",
            "range": "stddev: 0.000011584893563593747",
            "extra": "mean: 160.17972222219169 usec\nrounds: 1116"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.42898264852165,
            "unit": "iter/sec",
            "range": "stddev: 0.0005472216274306205",
            "extra": "mean: 60.86804164285756 msec\nrounds: 14"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.050416970042846,
            "unit": "iter/sec",
            "range": "stddev: 0.0017351419278628022",
            "extra": "mean: 198.00345316666323 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.2885106027741124,
            "unit": "iter/sec",
            "range": "stddev: 0.0046109729626252665",
            "extra": "mean: 304.0890302000008 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 20.628612810522135,
            "unit": "iter/sec",
            "range": "stddev: 0.00028873813136237055",
            "extra": "mean: 48.47635704762102 msec\nrounds: 21"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 270.2101961566252,
            "unit": "iter/sec",
            "range": "stddev: 0.00007608879852272497",
            "extra": "mean: 3.70082259745801 msec\nrounds: 236"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 273.5740999167368,
            "unit": "iter/sec",
            "range": "stddev: 0.00009993081499638714",
            "extra": "mean: 3.655316787314126 msec\nrounds: 268"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 299.25127840808494,
            "unit": "iter/sec",
            "range": "stddev: 0.000057146844662842685",
            "extra": "mean: 3.3416732764506802 msec\nrounds: 293"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 80.33747818943554,
            "unit": "iter/sec",
            "range": "stddev: 0.00028383509222498597",
            "extra": "mean: 12.447490542857256 msec\nrounds: 70"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 42.6568247782384,
            "unit": "iter/sec",
            "range": "stddev: 0.0013721590652798316",
            "extra": "mean: 23.442907558139567 msec\nrounds: 43"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 619.19662709684,
            "unit": "iter/sec",
            "range": "stddev: 0.00004249409931423593",
            "extra": "mean: 1.6149958773008688 msec\nrounds: 163"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.843217979971401,
            "unit": "iter/sec",
            "range": "stddev: 0.00026988526123955417",
            "extra": "mean: 67.37083571428671 msec\nrounds: 14"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.020261563011522,
            "unit": "iter/sec",
            "range": "stddev: 0.0008127742143103301",
            "extra": "mean: 142.4448349999974 msec\nrounds: 8"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 81.89962057706289,
            "unit": "iter/sec",
            "range": "stddev: 0.0005148112299060328",
            "extra": "mean: 12.210068776314499 msec\nrounds: 76"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.329044646252574,
            "unit": "iter/sec",
            "range": "stddev: 0.0028614344083895587",
            "extra": "mean: 752.4201710000028 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 42.7547957726117,
            "unit": "iter/sec",
            "range": "stddev: 0.0004187942966926203",
            "extra": "mean: 23.38918902380982 msec\nrounds: 42"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 234.55498403159137,
            "unit": "iter/sec",
            "range": "stddev: 0.0002554691541022062",
            "extra": "mean: 4.263392671567847 msec\nrounds: 204"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 271.8321555551559,
            "unit": "iter/sec",
            "range": "stddev: 0.00003595793710909527",
            "extra": "mean: 3.678740647726997 msec\nrounds: 264"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c57dd67928040631f4793e3a0b7206c5c0b4e6a7",
          "message": "docs(netcdf): replace the chunks= dimension-name keys no backend accepts (#1584)\n\n  Twelve snippets across six files documented `chunks=` as a mapping keyed                                   \n  by dimension name (`{\"time\": 24, \"lat\": 256, \"lon\": 256}`). No installed                                   \n  backend accepts that spelling: a chunks dict is keyed by integer axis                                      \n  index, or by the case-insensitive aliases `rows` / `cols` / `columns` /                                    \n  `bands`. Nine of the twelve raised `ValueError`; the other three sit on                                    \n  the `animate=` path, where the argument is discarded before the renderer                                   \n  sees it, so they silently did nothing at all.                                                              \n                                                                                                             \n  The spelling was not invented. `NetCDF.chunk(...).chunks` reports chunk                                    \n  sizes keyed by dimension name, so the read side cannot consume the write                                   \n  side's output and the pages used the spelling the API itself advertises.                                   \n  Teaching `chunks=` to accept dimension names is a backend decision and                                     \n  is not attempted here.                                                                                     \n                                                                                                             \n  - Rewrite all twelve: five in the lazy tutorial, two in the plotting                                       \n    tutorial, one each in the netcdf reference index and plot pages, one                                     \n    in README, and two code cells in the dask-lazy notebook that a                                           \n    quote-sensitive grep had missed, since .ipynb escapes its quotes.                                        \n  - State the accepted keys, their edges and the round-trip asymmetry at                                     \n    every seam documenting the argument: `read_array`, `plot`, `to_xarray`                                   \n    (facade and engine), `chunk`, `open_mfdataset` and the mesh                                              \n    `open_mfdataset`.                                                                                        \n  - Correct three seam behaviours documented wrongly or not at all:                                          \n    `to_xarray` swallows an unusable key and falls back to an eager read                                     \n    per variable instead of raising; `open_mfdataset` resolves keys                                          \n    against the per-file variable and treats `chunks=None` as `\"auto\"`                                       \n    rather than as the eager path every other seam gives it; and keys                                        \n    resolve against the stored rank, which `VariableInfo.shape` need not                                     \n    show, so `{0: 1}` can silently chunk rows.                                                               \n  - Add `tests/netcdf/io/test_chunks_key_contract.py` and four plot cases                                    \n    — 52 tests pinning the accepted vocabulary by resolved chunk layout                                      \n    rather than by \"did not raise\", every rejection class, `bands` arity                                     \n    across 2-D/3-D/4-D, the non-round-trippable `chunk()` report, the                                        \n    per-variable `to_xarray` fallback, and the animate-inert versus                                          \n    static-raises asymmetry.\n                                                                                                           \n  Nothing in these pages had ever been executed: no markdown-exec,                                           \n  pytest-codeblocks or mktestdocs is configured, and nbval skips the one                                     \n  notebook involved. Every spec written here was run against a variable of                                   \n  the shape its page describes. No executable source line changed — the                                      \n  three touched modules are AST-identical to main once docstrings are                                        \n  stripped.                                                                                                  \n                                                                                                             \n  Closes #1582",
          "timestamp": "2026-11-16T16:11:41Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/c57dd67928040631f4793e3a0b7206c5c0b4e6a7"
        },
        "date": 1794918949799,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5026.0587481725115,
            "unit": "iter/sec",
            "range": "stddev: 0.00003561879928749374",
            "extra": "mean: 198.9630543740864 usec\nrounds: 423"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 37.316399768100894,
            "unit": "iter/sec",
            "range": "stddev: 0.0006067570923932161",
            "extra": "mean: 26.79786919998719 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 39.052644219669276,
            "unit": "iter/sec",
            "range": "stddev: 0.00013834466378714853",
            "extra": "mean: 25.60646071428729 msec\nrounds: 35"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.96992252669196,
            "unit": "iter/sec",
            "range": "stddev: 0.0004989150961447719",
            "extra": "mean: 251.8940843999985 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 6.668647477255602,
            "unit": "iter/sec",
            "range": "stddev: 0.00037914210528703187",
            "extra": "mean: 149.95544500000133 msec\nrounds: 7"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 139.21184849687316,
            "unit": "iter/sec",
            "range": "stddev: 0.00025917814286865527",
            "extra": "mean: 7.183296614457792 msec\nrounds: 83"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 4.262888871358902,
            "unit": "iter/sec",
            "range": "stddev: 0.05201104016920388",
            "extra": "mean: 234.58270439999183 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.172433160531022,
            "unit": "iter/sec",
            "range": "stddev: 0.05375852185481761",
            "extra": "mean: 239.66830900000105 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.066018530135452,
            "unit": "iter/sec",
            "range": "stddev: 0.000519701483091169",
            "extra": "mean: 326.1558891999982 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.607785899608832,
            "unit": "iter/sec",
            "range": "stddev: 0.003003465513183121",
            "extra": "mean: 94.27037927272605 msec\nrounds: 11"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 129.24376213625288,
            "unit": "iter/sec",
            "range": "stddev: 0.00008499300105991292",
            "extra": "mean: 7.737317325580232 msec\nrounds: 86"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 52.83213456607938,
            "unit": "iter/sec",
            "range": "stddev: 0.0011260535071480992",
            "extra": "mean: 18.92787426086784 msec\nrounds: 23"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 114.13139366073554,
            "unit": "iter/sec",
            "range": "stddev: 0.00008492233308966887",
            "extra": "mean: 8.761831148514474 msec\nrounds: 101"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 95.21933860344716,
            "unit": "iter/sec",
            "range": "stddev: 0.0001587459515651797",
            "extra": "mean: 10.502068326315781 msec\nrounds: 95"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 380.89259895186217,
            "unit": "iter/sec",
            "range": "stddev: 0.00004760226231658306",
            "extra": "mean: 2.625412000001558 msec\nrounds: 317"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 243.75417010051828,
            "unit": "iter/sec",
            "range": "stddev: 0.00016703402904399498",
            "extra": "mean: 4.102493916668685 msec\nrounds: 108"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 844.6131887968054,
            "unit": "iter/sec",
            "range": "stddev: 0.000011315949554415358",
            "extra": "mean: 1.1839739341799187 msec\nrounds: 471"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 541.569601039206,
            "unit": "iter/sec",
            "range": "stddev: 0.00012069019524611471",
            "extra": "mean: 1.8464847326753977 msec\nrounds: 303"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4480.302173586463,
            "unit": "iter/sec",
            "range": "stddev: 0.00001826519077647777",
            "extra": "mean: 223.19923104639707 usec\nrounds: 1108"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 18.92381084620482,
            "unit": "iter/sec",
            "range": "stddev: 0.00012500889597044518",
            "extra": "mean: 52.843478944440555 msec\nrounds: 18"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.798074707933415,
            "unit": "iter/sec",
            "range": "stddev: 0.0006321742235112594",
            "extra": "mean: 172.4710443333398 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.151130707148982,
            "unit": "iter/sec",
            "range": "stddev: 0.01654987571863747",
            "extra": "mean: 240.898220400004 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.501036289162695,
            "unit": "iter/sec",
            "range": "stddev: 0.00015582558849561024",
            "extra": "mean: 37.73437344444296 msec\nrounds: 27"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 355.89657524330715,
            "unit": "iter/sec",
            "range": "stddev: 0.00004320056538483789",
            "extra": "mean: 2.8098050657451656 msec\nrounds: 289"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 360.27007517965905,
            "unit": "iter/sec",
            "range": "stddev: 0.00002970233371633724",
            "extra": "mean: 2.775695426552764 msec\nrounds: 354"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 388.24484507543946,
            "unit": "iter/sec",
            "range": "stddev: 0.00002416924217148037",
            "extra": "mean: 2.5756942112282033 msec\nrounds: 374"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 106.31690265656145,
            "unit": "iter/sec",
            "range": "stddev: 0.00019960041237306026",
            "extra": "mean: 9.405842109888479 msec\nrounds: 91"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 49.58781096343339,
            "unit": "iter/sec",
            "range": "stddev: 0.0004851813848284136",
            "extra": "mean: 20.166246111114106 msec\nrounds: 45"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 939.3765069793117,
            "unit": "iter/sec",
            "range": "stddev: 0.000023752403664208304",
            "extra": "mean: 1.0645358837167764 msec\nrounds: 215"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 19.91542726606348,
            "unit": "iter/sec",
            "range": "stddev: 0.0009735615812075036",
            "extra": "mean: 50.212329700002556 msec\nrounds: 20"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.725533747552529,
            "unit": "iter/sec",
            "range": "stddev: 0.001215762728577843",
            "extra": "mean: 102.82212019999974 msec\nrounds: 10"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 105.14747959562338,
            "unit": "iter/sec",
            "range": "stddev: 0.0007209467414413704",
            "extra": "mean: 9.51045145205386 msec\nrounds: 73"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.9728592186888854,
            "unit": "iter/sec",
            "range": "stddev: 0.0009433985491211126",
            "extra": "mean: 506.87853980000455 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 62.54689988073615,
            "unit": "iter/sec",
            "range": "stddev: 0.00024078577361970197",
            "extra": "mean: 15.988002633332599 msec\nrounds: 60"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 283.43596605996913,
            "unit": "iter/sec",
            "range": "stddev: 0.000025093074912068057",
            "extra": "mean: 3.52813375769122 msec\nrounds: 260"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 391.4193877409878,
            "unit": "iter/sec",
            "range": "stddev: 0.00007206660282798692",
            "extra": "mean: 2.554804466307442 msec\nrounds: 371"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c57dd67928040631f4793e3a0b7206c5c0b4e6a7",
          "message": "docs(netcdf): replace the chunks= dimension-name keys no backend accepts (#1584)\n\n  Twelve snippets across six files documented `chunks=` as a mapping keyed                                   \n  by dimension name (`{\"time\": 24, \"lat\": 256, \"lon\": 256}`). No installed                                   \n  backend accepts that spelling: a chunks dict is keyed by integer axis                                      \n  index, or by the case-insensitive aliases `rows` / `cols` / `columns` /                                    \n  `bands`. Nine of the twelve raised `ValueError`; the other three sit on                                    \n  the `animate=` path, where the argument is discarded before the renderer                                   \n  sees it, so they silently did nothing at all.                                                              \n                                                                                                             \n  The spelling was not invented. `NetCDF.chunk(...).chunks` reports chunk                                    \n  sizes keyed by dimension name, so the read side cannot consume the write                                   \n  side's output and the pages used the spelling the API itself advertises.                                   \n  Teaching `chunks=` to accept dimension names is a backend decision and                                     \n  is not attempted here.                                                                                     \n                                                                                                             \n  - Rewrite all twelve: five in the lazy tutorial, two in the plotting                                       \n    tutorial, one each in the netcdf reference index and plot pages, one                                     \n    in README, and two code cells in the dask-lazy notebook that a                                           \n    quote-sensitive grep had missed, since .ipynb escapes its quotes.                                        \n  - State the accepted keys, their edges and the round-trip asymmetry at                                     \n    every seam documenting the argument: `read_array`, `plot`, `to_xarray`                                   \n    (facade and engine), `chunk`, `open_mfdataset` and the mesh                                              \n    `open_mfdataset`.                                                                                        \n  - Correct three seam behaviours documented wrongly or not at all:                                          \n    `to_xarray` swallows an unusable key and falls back to an eager read                                     \n    per variable instead of raising; `open_mfdataset` resolves keys                                          \n    against the per-file variable and treats `chunks=None` as `\"auto\"`                                       \n    rather than as the eager path every other seam gives it; and keys                                        \n    resolve against the stored rank, which `VariableInfo.shape` need not                                     \n    show, so `{0: 1}` can silently chunk rows.                                                               \n  - Add `tests/netcdf/io/test_chunks_key_contract.py` and four plot cases                                    \n    — 52 tests pinning the accepted vocabulary by resolved chunk layout                                      \n    rather than by \"did not raise\", every rejection class, `bands` arity                                     \n    across 2-D/3-D/4-D, the non-round-trippable `chunk()` report, the                                        \n    per-variable `to_xarray` fallback, and the animate-inert versus                                          \n    static-raises asymmetry.\n                                                                                                           \n  Nothing in these pages had ever been executed: no markdown-exec,                                           \n  pytest-codeblocks or mktestdocs is configured, and nbval skips the one                                     \n  notebook involved. Every spec written here was run against a variable of                                   \n  the shape its page describes. No executable source line changed — the                                      \n  three touched modules are AST-identical to main once docstrings are                                        \n  stripped.                                                                                                  \n                                                                                                             \n  Closes #1582",
          "timestamp": "2026-11-16T16:11:41Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/c57dd67928040631f4793e3a0b7206c5c0b4e6a7"
        },
        "date": 1795004716292,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2787.565248398146,
            "unit": "iter/sec",
            "range": "stddev: 0.000024638778671487122",
            "extra": "mean: 358.7359975070154 usec\nrounds: 401"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 31.968810307973236,
            "unit": "iter/sec",
            "range": "stddev: 0.0007598857881451429",
            "extra": "mean: 31.28048839998883 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 36.41768563038234,
            "unit": "iter/sec",
            "range": "stddev: 0.0005512526935089642",
            "extra": "mean: 27.459185906248962 msec\nrounds: 32"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0634259896238305,
            "unit": "iter/sec",
            "range": "stddev: 0.0015513734453353088",
            "extra": "mean: 326.43191100000877 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 4.93624710496053,
            "unit": "iter/sec",
            "range": "stddev: 0.001139327977405975",
            "extra": "mean: 202.58305119998568 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 108.42412046356104,
            "unit": "iter/sec",
            "range": "stddev: 0.00019397408864891847",
            "extra": "mean: 9.223039999997768 msec\nrounds: 78"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.5134911966735562,
            "unit": "iter/sec",
            "range": "stddev: 0.0581202348012954",
            "extra": "mean: 397.85299479999594 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.6327305730036747,
            "unit": "iter/sec",
            "range": "stddev: 0.060511176542187704",
            "extra": "mean: 379.8337779999656 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.560219530476828,
            "unit": "iter/sec",
            "range": "stddev: 0.0011960836401154783",
            "extra": "mean: 640.9354456000074 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.988662797365148,
            "unit": "iter/sec",
            "range": "stddev: 0.004122565199971964",
            "extra": "mean: 111.2512531111002 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 105.5961858604691,
            "unit": "iter/sec",
            "range": "stddev: 0.0002900391858187177",
            "extra": "mean: 9.470039015626597 msec\nrounds: 64"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 45.761008460851926,
            "unit": "iter/sec",
            "range": "stddev: 0.0006719241652300776",
            "extra": "mean: 21.85266526316809 msec\nrounds: 19"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 74.21162242820022,
            "unit": "iter/sec",
            "range": "stddev: 0.0002469463957578394",
            "extra": "mean: 13.474978275370553 msec\nrounds: 69"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 59.727162795456934,
            "unit": "iter/sec",
            "range": "stddev: 0.000680561145331021",
            "extra": "mean: 16.74280098360982 msec\nrounds: 61"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 341.3173119338204,
            "unit": "iter/sec",
            "range": "stddev: 0.00008024491742936124",
            "extra": "mean: 2.9298250192298907 msec\nrounds: 260"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 216.31989629622848,
            "unit": "iter/sec",
            "range": "stddev: 0.0001281277206202427",
            "extra": "mean: 4.622783281250283 msec\nrounds: 96"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 850.1864625996714,
            "unit": "iter/sec",
            "range": "stddev: 0.00022648717560558383",
            "extra": "mean: 1.1762125651145208 msec\nrounds: 430"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 442.30541211846844,
            "unit": "iter/sec",
            "range": "stddev: 0.00019211236286284007",
            "extra": "mean: 2.2608812205358157 msec\nrounds: 263"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6144.633406066011,
            "unit": "iter/sec",
            "range": "stddev: 0.000009796929057741928",
            "extra": "mean: 162.74363886587525 usec\nrounds: 1199"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.766130974885165,
            "unit": "iter/sec",
            "range": "stddev: 0.00025846237293658444",
            "extra": "mean: 59.64405273333189 msec\nrounds: 15"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.148396346615767,
            "unit": "iter/sec",
            "range": "stddev: 0.00025294313152514315",
            "extra": "mean: 194.23523999999284 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.441911625050149,
            "unit": "iter/sec",
            "range": "stddev: 0.002781665257354296",
            "extra": "mean: 290.5362220000143 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 21.001844356198312,
            "unit": "iter/sec",
            "range": "stddev: 0.0001269691956178966",
            "extra": "mean: 47.61486577272287 msec\nrounds: 22"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 273.61784281295803,
            "unit": "iter/sec",
            "range": "stddev: 0.00006528670336563406",
            "extra": "mean: 3.654732417006841 msec\nrounds: 247"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 274.99821971000426,
            "unit": "iter/sec",
            "range": "stddev: 0.0000781120665086108",
            "extra": "mean: 3.6363871775407737 msec\nrounds: 276"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 302.331184761033,
            "unit": "iter/sec",
            "range": "stddev: 0.00003544451588757466",
            "extra": "mean: 3.307631003366109 msec\nrounds: 297"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 81.71659045293762,
            "unit": "iter/sec",
            "range": "stddev: 0.00011382545951569636",
            "extra": "mean: 12.237417083326818 msec\nrounds: 72"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 45.105554321640845,
            "unit": "iter/sec",
            "range": "stddev: 0.0007762520479089239",
            "extra": "mean: 22.17021861363574 msec\nrounds: 44"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 611.16867434383,
            "unit": "iter/sec",
            "range": "stddev: 0.00012258843555356584",
            "extra": "mean: 1.6362095146215265 msec\nrounds: 171"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.647607106556748,
            "unit": "iter/sec",
            "range": "stddev: 0.004460755654787727",
            "extra": "mean: 68.27053679999153 msec\nrounds: 15"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.866558873194027,
            "unit": "iter/sec",
            "range": "stddev: 0.005848437501954624",
            "extra": "mean: 145.63335412499612 msec\nrounds: 8"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 85.41224595787473,
            "unit": "iter/sec",
            "range": "stddev: 0.0008078226172566327",
            "extra": "mean: 11.707923012505717 msec\nrounds: 80"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.3306994600203332,
            "unit": "iter/sec",
            "range": "stddev: 0.003256120794284432",
            "extra": "mean: 751.4844862000018 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 42.07746516723378,
            "unit": "iter/sec",
            "range": "stddev: 0.001052396243656446",
            "extra": "mean: 23.765690162788413 msec\nrounds: 43"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 239.1120613869663,
            "unit": "iter/sec",
            "range": "stddev: 0.00015122549404303462",
            "extra": "mean: 4.182139513161793 msec\nrounds: 228"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 273.4758081821977,
            "unit": "iter/sec",
            "range": "stddev: 0.000034511002565515416",
            "extra": "mean: 3.6566305687037968 msec\nrounds: 262"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "5957c92b6a969a8b5f74787bdf04c4b86dc0a698",
          "message": "refactor(dataset)!: route lazy/dask ops through the compute-backend seam (#1592)\n\n\n\n- read_array(chunks=) / map_blocks, DatasetCollection.data and its time\n  reductions, the compute=False deferrals (to_file / reproject / align),\n  and the lazy focal filters now delegate to pyramids-lazy backend methods\n  via a new require_backend_method() helper, so a bare pyramids-core carries\n  no runtime dask import.\n- move the time-reduction builders and the mode/trend numpy kernels out of\n  _reduce_ops into the backend; core keeps only the op tables and\n  validate_time_op.\n- lazy_support additively re-exports reduce_axis and the _SUPPORTED_OPS /\n  _NAN_TABLE tables the backend needs.\n- the new backend ops are duck-typed (resolved via getattr), not\n  ComputeBackend Protocol members, so no COMPUTE_BACKEND_API_VERSION bump\n  and already-released plugins keep passing the structural check.\n- temporary co-development state: the test-env pyramids-lazy dependency is\n  pinned to the feat/41 branch (the published [lazy] extra is untouched);\n  revert that pin and raise the [lazy] floor to >=0.2.1 once pyramids-lazy\n  0.2.1 is released.\n\nBREAKING CHANGE: the lazy raster surface (read_array(chunks=), map_blocks,\nDatasetCollection.data and its reductions, compute=False, lazy focal filters)\nnow requires the pyramids-lazy backend; a bare install with only dask\ninstalled no longer provides it.\n\nCloses #1590",
          "timestamp": "2026-11-19T08:25:09Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/5957c92b6a969a8b5f74787bdf04c4b86dc0a698"
        },
        "date": 1795090741582,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5049.379438714048,
            "unit": "iter/sec",
            "range": "stddev: 0.00003083214389802619",
            "extra": "mean: 198.0441383218123 usec\nrounds: 441"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 36.13229846865234,
            "unit": "iter/sec",
            "range": "stddev: 0.0012193134049502403",
            "extra": "mean: 27.67606940000178 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 38.45939783059898,
            "unit": "iter/sec",
            "range": "stddev: 0.0002595502987743235",
            "extra": "mean: 26.00144714705809 msec\nrounds: 34"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.8445520874602876,
            "unit": "iter/sec",
            "range": "stddev: 0.0007187659190334348",
            "extra": "mean: 260.10832400000083 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 6.61419650406862,
            "unit": "iter/sec",
            "range": "stddev: 0.0004367893261191839",
            "extra": "mean: 151.18994414285478 msec\nrounds: 7"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 139.3580036904885,
            "unit": "iter/sec",
            "range": "stddev: 0.0002466944634693442",
            "extra": "mean: 7.17576295238113 msec\nrounds: 84"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 4.172331023263953,
            "unit": "iter/sec",
            "range": "stddev: 0.055121572695326956",
            "extra": "mean: 239.67417599999408 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.138474947680702,
            "unit": "iter/sec",
            "range": "stddev: 0.057687313945994155",
            "extra": "mean: 241.63490479999723 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.067204677596107,
            "unit": "iter/sec",
            "range": "stddev: 0.00063897843457869",
            "extra": "mean: 326.02975839999715 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.747389267892203,
            "unit": "iter/sec",
            "range": "stddev: 0.0038948197348688475",
            "extra": "mean: 93.04585281818137 msec\nrounds: 11"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 126.41676313574816,
            "unit": "iter/sec",
            "range": "stddev: 0.00012484353478018766",
            "extra": "mean: 7.910343337348271 msec\nrounds: 83"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 53.069210664971614,
            "unit": "iter/sec",
            "range": "stddev: 0.0007909356375371656",
            "extra": "mean: 18.84331776315737 msec\nrounds: 38"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 113.65800277480633,
            "unit": "iter/sec",
            "range": "stddev: 0.00009338555088698706",
            "extra": "mean: 8.798324584159083 msec\nrounds: 101"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 95.41803030289643,
            "unit": "iter/sec",
            "range": "stddev: 0.00006745724563461634",
            "extra": "mean: 10.480199568421032 msec\nrounds: 95"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 375.31131326399293,
            "unit": "iter/sec",
            "range": "stddev: 0.000022974630049809963",
            "extra": "mean: 2.6644547197451596 msec\nrounds: 314"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 236.6738100757998,
            "unit": "iter/sec",
            "range": "stddev: 0.00024332865243144544",
            "extra": "mean: 4.2252245809527 msec\nrounds: 105"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 834.2618355033354,
            "unit": "iter/sec",
            "range": "stddev: 0.00008696290103565543",
            "extra": "mean: 1.1986644449541068 msec\nrounds: 436"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 532.5387909901029,
            "unit": "iter/sec",
            "range": "stddev: 0.00004328532986033742",
            "extra": "mean: 1.8777974805192823 msec\nrounds: 308"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4172.621109339281,
            "unit": "iter/sec",
            "range": "stddev: 0.000024690868911733508",
            "extra": "mean: 239.65751353789855 usec\nrounds: 1108"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 18.911230274297576,
            "unit": "iter/sec",
            "range": "stddev: 0.00009845434438325323",
            "extra": "mean: 52.878632722224786 msec\nrounds: 18"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.767054643249318,
            "unit": "iter/sec",
            "range": "stddev: 0.004826442536726904",
            "extra": "mean: 173.39873850000012 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.249271733677221,
            "unit": "iter/sec",
            "range": "stddev: 0.004522540841147544",
            "extra": "mean: 235.3344438000022 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.282579257386196,
            "unit": "iter/sec",
            "range": "stddev: 0.00023851945290281705",
            "extra": "mean: 38.04801614814763 msec\nrounds: 27"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 357.2102745812104,
            "unit": "iter/sec",
            "range": "stddev: 0.00003080381531735219",
            "extra": "mean: 2.799471547038756 msec\nrounds: 287"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 361.30970208950276,
            "unit": "iter/sec",
            "range": "stddev: 0.000025815184035040007",
            "extra": "mean: 2.7677086837604 msec\nrounds: 351"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 387.59934833279806,
            "unit": "iter/sec",
            "range": "stddev: 0.000021554044367713185",
            "extra": "mean: 2.5799836978605715 msec\nrounds: 374"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 106.4293794167551,
            "unit": "iter/sec",
            "range": "stddev: 0.00020557800217543108",
            "extra": "mean: 9.395901822223449 msec\nrounds: 90"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 48.6119812880818,
            "unit": "iter/sec",
            "range": "stddev: 0.00034380208920827725",
            "extra": "mean: 20.571060333333296 msec\nrounds: 45"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 939.9631419112785,
            "unit": "iter/sec",
            "range": "stddev: 0.000030375140765193328",
            "extra": "mean: 1.0638715024151322 msec\nrounds: 207"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 19.3171226737474,
            "unit": "iter/sec",
            "range": "stddev: 0.0005306652161173196",
            "extra": "mean: 51.76754410526329 msec\nrounds: 19"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.592215927518426,
            "unit": "iter/sec",
            "range": "stddev: 0.0010888816229848114",
            "extra": "mean: 104.25119779999648 msec\nrounds: 10"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 98.50214868764616,
            "unit": "iter/sec",
            "range": "stddev: 0.0009231103413281473",
            "extra": "mean: 10.15206280597021 msec\nrounds: 67"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.956153741109895,
            "unit": "iter/sec",
            "range": "stddev: 0.00339932100257615",
            "extra": "mean: 511.20726299999995 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 62.251053421291815,
            "unit": "iter/sec",
            "range": "stddev: 0.00036541931949826234",
            "extra": "mean: 16.063985186441336 msec\nrounds: 59"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 281.34457828431204,
            "unit": "iter/sec",
            "range": "stddev: 0.00008967541087209656",
            "extra": "mean: 3.5543603011587184 msec\nrounds: 259"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 391.3190458586318,
            "unit": "iter/sec",
            "range": "stddev: 0.0000742868021230938",
            "extra": "mean: 2.5554595683064725 msec\nrounds: 366"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a23f9ec7800621edba625d58716e7ef96fe5e5ed",
          "message": "release: 0.81.0 (#1595)",
          "timestamp": "2026-11-19T18:37:38Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/a23f9ec7800621edba625d58716e7ef96fe5e5ed"
        },
        "date": 1795177156351,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 3726.041333539178,
            "unit": "iter/sec",
            "range": "stddev: 0.00003332322902491252",
            "extra": "mean: 268.3813491274802 usec\nrounds: 401"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 28.849777988555626,
            "unit": "iter/sec",
            "range": "stddev: 0.0010481740493612694",
            "extra": "mean: 34.662311799996814 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 32.81032641840731,
            "unit": "iter/sec",
            "range": "stddev: 0.0005376630649501107",
            "extra": "mean: 30.478209428571187 msec\nrounds: 28"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0870486039429004,
            "unit": "iter/sec",
            "range": "stddev: 0.004080967152863595",
            "extra": "mean: 323.9339991999998 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 5.226268680685454,
            "unit": "iter/sec",
            "range": "stddev: 0.0016870252866692072",
            "extra": "mean: 191.34110033333465 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 106.25826844288223,
            "unit": "iter/sec",
            "range": "stddev: 0.00026282628938775467",
            "extra": "mean: 9.411032333333544 msec\nrounds: 69"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.338287342848036,
            "unit": "iter/sec",
            "range": "stddev: 0.06467920805531877",
            "extra": "mean: 299.5548007999986 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.35292306800369,
            "unit": "iter/sec",
            "range": "stddev: 0.062323727689994404",
            "extra": "mean: 298.24722479999934 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.432246438415792,
            "unit": "iter/sec",
            "range": "stddev: 0.0009469443486666904",
            "extra": "mean: 411.14254880000374 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.34766618341861,
            "unit": "iter/sec",
            "range": "stddev: 0.004465884262443229",
            "extra": "mean: 119.79396133333056 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 104.0674220872875,
            "unit": "iter/sec",
            "range": "stddev: 0.00011418397244500106",
            "extra": "mean: 9.609155102941253 msec\nrounds: 68"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 43.09505723591522,
            "unit": "iter/sec",
            "range": "stddev: 0.0012789746807082033",
            "extra": "mean: 23.20451727272808 msec\nrounds: 33"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 87.26834524668142,
            "unit": "iter/sec",
            "range": "stddev: 0.0003639392590250958",
            "extra": "mean: 11.45890869333319 msec\nrounds: 75"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 73.47292714692601,
            "unit": "iter/sec",
            "range": "stddev: 0.00035897587299749286",
            "extra": "mean: 13.610455426667158 msec\nrounds: 75"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 311.7467707868523,
            "unit": "iter/sec",
            "range": "stddev: 0.00006131127915267927",
            "extra": "mean: 3.2077317031255492 msec\nrounds: 256"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 213.89443904235057,
            "unit": "iter/sec",
            "range": "stddev: 0.00021864173073287384",
            "extra": "mean: 4.675203359550654 msec\nrounds: 89"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 812.8268126426179,
            "unit": "iter/sec",
            "range": "stddev: 0.000014232040792057708",
            "extra": "mean: 1.2302743763445192 msec\nrounds: 372"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 450.43427506163084,
            "unit": "iter/sec",
            "range": "stddev: 0.00004758168492931133",
            "extra": "mean: 2.2200797216490122 msec\nrounds: 291"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4157.985693213926,
            "unit": "iter/sec",
            "range": "stddev: 0.000015655300307635162",
            "extra": "mean: 240.50106801282598 usec\nrounds: 941"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 14.644236853367344,
            "unit": "iter/sec",
            "range": "stddev: 0.00035048442050559386",
            "extra": "mean: 68.28624871428904 msec\nrounds: 14"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.5061665898425245,
            "unit": "iter/sec",
            "range": "stddev: 0.0018396297886180547",
            "extra": "mean: 221.9181160000005 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.3457291505421813,
            "unit": "iter/sec",
            "range": "stddev: 0.02161121930508526",
            "extra": "mean: 298.88850980000825 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 21.89795232317418,
            "unit": "iter/sec",
            "range": "stddev: 0.0002525349229602138",
            "extra": "mean: 45.66637031818355 msec\nrounds: 22"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 287.72582874962734,
            "unit": "iter/sec",
            "range": "stddev: 0.000042713196050281636",
            "extra": "mean: 3.475530870293115 msec\nrounds: 239"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 290.71949996489815,
            "unit": "iter/sec",
            "range": "stddev: 0.000037694482440323295",
            "extra": "mean: 3.439741744605165 msec\nrounds: 278"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 314.0750678169549,
            "unit": "iter/sec",
            "range": "stddev: 0.00006543240444421834",
            "extra": "mean: 3.1839521899993883 msec\nrounds: 300"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 87.11890913357172,
            "unit": "iter/sec",
            "range": "stddev: 0.00011080196039468508",
            "extra": "mean: 11.478564297296106 msec\nrounds: 74"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 61.20011605989726,
            "unit": "iter/sec",
            "range": "stddev: 0.0005076849617317117",
            "extra": "mean: 16.3398382941184 msec\nrounds: 51"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 726.7094021918782,
            "unit": "iter/sec",
            "range": "stddev: 0.00003540886822423202",
            "extra": "mean: 1.3760658620678792 msec\nrounds: 174"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 16.574979179338374,
            "unit": "iter/sec",
            "range": "stddev: 0.00086128059975934",
            "extra": "mean: 60.33190082353499 msec\nrounds: 17"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.89875088077382,
            "unit": "iter/sec",
            "range": "stddev: 0.0014634953787155192",
            "extra": "mean: 126.60229637499754 msec\nrounds: 8"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 87.40961789441472,
            "unit": "iter/sec",
            "range": "stddev: 0.000703564996756257",
            "extra": "mean: 11.440388644736288 msec\nrounds: 76"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.489717439298658,
            "unit": "iter/sec",
            "range": "stddev: 0.00578449974376525",
            "extra": "mean: 671.2682376000032 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 47.62857496109857,
            "unit": "iter/sec",
            "range": "stddev: 0.0001191011639806564",
            "extra": "mean: 20.99579928261063 msec\nrounds: 46"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 221.7414200704709,
            "unit": "iter/sec",
            "range": "stddev: 0.00004754901121681105",
            "extra": "mean: 4.50975735468003 msec\nrounds: 203"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 306.5803298951694,
            "unit": "iter/sec",
            "range": "stddev: 0.00005848257852544238",
            "extra": "mean: 3.261787865979318 msec\nrounds: 291"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a23f9ec7800621edba625d58716e7ef96fe5e5ed",
          "message": "release: 0.81.0 (#1595)",
          "timestamp": "2026-11-19T18:37:38Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/a23f9ec7800621edba625d58716e7ef96fe5e5ed"
        },
        "date": 1795262017552,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4218.779476743495,
            "unit": "iter/sec",
            "range": "stddev: 0.00002274322569161373",
            "extra": "mean: 237.03538085188254 usec\nrounds: 470"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 35.813278732897345,
            "unit": "iter/sec",
            "range": "stddev: 0.0008179452873721579",
            "extra": "mean: 27.922603999991225 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 45.10798841148362,
            "unit": "iter/sec",
            "range": "stddev: 0.0003713580596421574",
            "extra": "mean: 22.169022277779504 msec\nrounds: 36"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.6083781940261312,
            "unit": "iter/sec",
            "range": "stddev: 0.0007775689636988995",
            "extra": "mean: 277.1328132000008 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 6.144475469539769,
            "unit": "iter/sec",
            "range": "stddev: 0.0020592365454163695",
            "extra": "mean: 162.74782199999598 msec\nrounds: 7"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 137.9262929391033,
            "unit": "iter/sec",
            "range": "stddev: 0.0005164386561524933",
            "extra": "mean: 7.250249235956167 msec\nrounds: 89"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.8109637382548542,
            "unit": "iter/sec",
            "range": "stddev: 0.06575483284233198",
            "extra": "mean: 262.4008174000437 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.9825733423142897,
            "unit": "iter/sec",
            "range": "stddev: 0.0013038771943332463",
            "extra": "mean: 251.09393199998064 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.6528152824179747,
            "unit": "iter/sec",
            "range": "stddev: 0.000696827035739417",
            "extra": "mean: 376.95802140001433 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 11.138384166676772,
            "unit": "iter/sec",
            "range": "stddev: 0.0023335435095428654",
            "extra": "mean: 89.7796291666566 msec\nrounds: 12"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 144.3613940494193,
            "unit": "iter/sec",
            "range": "stddev: 0.0003988616211895577",
            "extra": "mean: 6.9270597349431915 msec\nrounds: 83"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 55.604104322788956,
            "unit": "iter/sec",
            "range": "stddev: 0.0010214823136561193",
            "extra": "mean: 17.9842839333383 msec\nrounds: 45"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 109.4690539515223,
            "unit": "iter/sec",
            "range": "stddev: 0.0001697795602948481",
            "extra": "mean: 9.135001755316564 msec\nrounds: 94"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 89.80148938674489,
            "unit": "iter/sec",
            "range": "stddev: 0.00020648569979331985",
            "extra": "mean: 11.135672769226973 msec\nrounds: 91"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 480.9987230331407,
            "unit": "iter/sec",
            "range": "stddev: 0.00007314024734781911",
            "extra": "mean: 2.0790075983862857 msec\nrounds: 371"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 259.32128588475143,
            "unit": "iter/sec",
            "range": "stddev: 0.00021087925618466986",
            "extra": "mean: 3.85622027358149 msec\nrounds: 106"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 851.232773053874,
            "unit": "iter/sec",
            "range": "stddev: 0.00007953341256275669",
            "extra": "mean: 1.1747667989948394 msec\nrounds: 597"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 658.5735973590822,
            "unit": "iter/sec",
            "range": "stddev: 0.00021356773216396702",
            "extra": "mean: 1.5184331774156405 msec\nrounds: 310"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 8203.512190703295,
            "unit": "iter/sec",
            "range": "stddev: 0.000009050564990680043",
            "extra": "mean: 121.89900822397254 usec\nrounds: 1216"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.81425721206107,
            "unit": "iter/sec",
            "range": "stddev: 0.000182206894294133",
            "extra": "mean: 50.468709944438054 msec\nrounds: 18"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.754491259583376,
            "unit": "iter/sec",
            "range": "stddev: 0.0018464795825802276",
            "extra": "mean: 173.77730800001245 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.021730801430321,
            "unit": "iter/sec",
            "range": "stddev: 0.006187771483021653",
            "extra": "mean: 248.64916359999825 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 27.028426634168262,
            "unit": "iter/sec",
            "range": "stddev: 0.00011327507705971857",
            "extra": "mean: 36.99808403704268 msec\nrounds: 27"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 361.21418059377163,
            "unit": "iter/sec",
            "range": "stddev: 0.00002167452519030835",
            "extra": "mean: 2.76844059210571 msec\nrounds: 304"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 364.8782094732589,
            "unit": "iter/sec",
            "range": "stddev: 0.000022864882428373824",
            "extra": "mean: 2.740640504248275 msec\nrounds: 353"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 395.85138781399223,
            "unit": "iter/sec",
            "range": "stddev: 0.000022072915992134903",
            "extra": "mean: 2.526200566132391 msec\nrounds: 378"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 106.4001196252452,
            "unit": "iter/sec",
            "range": "stddev: 0.00004091618198125738",
            "extra": "mean: 9.398485673908334 msec\nrounds: 92"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 56.15090797758403,
            "unit": "iter/sec",
            "range": "stddev: 0.0003197447300307628",
            "extra": "mean: 17.80915101852332 msec\nrounds: 54"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 735.9663271922794,
            "unit": "iter/sec",
            "range": "stddev: 0.00001554588142013678",
            "extra": "mean: 1.358757816835197 msec\nrounds: 202"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 18.253323436636762,
            "unit": "iter/sec",
            "range": "stddev: 0.0003131048608172222",
            "extra": "mean: 54.7845439473708 msec\nrounds: 19"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.550781211769904,
            "unit": "iter/sec",
            "range": "stddev: 0.00027994452736754716",
            "extra": "mean: 116.94837877778103 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 90.31783427700663,
            "unit": "iter/sec",
            "range": "stddev: 0.0003533802094987469",
            "extra": "mean: 11.072010395344288 msec\nrounds: 86"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.7168544872740215,
            "unit": "iter/sec",
            "range": "stddev: 0.06581958111651262",
            "extra": "mean: 582.4605448000284 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 58.91192929886663,
            "unit": "iter/sec",
            "range": "stddev: 0.0005895859800976528",
            "extra": "mean: 16.974490767852654 msec\nrounds: 56"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 279.18444439772526,
            "unit": "iter/sec",
            "range": "stddev: 0.00004086891188638294",
            "extra": "mean: 3.5818614541983695 msec\nrounds: 262"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 302.05386616259784,
            "unit": "iter/sec",
            "range": "stddev: 0.000025148935074386635",
            "extra": "mean: 3.3106677716275033 msec\nrounds: 289"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "id": "3376b807865b21a4c11fbc5d33277ec027319191",
          "message": "fix(ci): run the benchmarks in the one env that has a compute backend\n\nEvery benchmarks run since 2026-11-30 has failed -- all 17 non-skipped runs\nin the visible history -- on the same three benchmarks:\n\n    FAILED benchmarks/test_bench_collection.py::test_mean_reduction\n    FAILED benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded\n    FAILED benchmarks/test_bench_netcdf.py::test_read_array_lazy\n    OptionalPackageDoesNotExist: pyramids' lazy/dask operations require the\n    pyramids-lazy backend, which is not installed.\n\nThose three measure the lazy/dask path, and core ships no lazy engine:\n`base/_compute_backend.py:680-697` resolves a `pyramids.compute_backend`\nentry point and raises when the registry is empty. Measured in `dev`:\n`dask importable: False`, `pyramids-lazy installed: False`,\n`compute_backend entry points: []`. The job was pointed at an environment\nthat cannot run a third of what it collects.\n\n`e2e` is the one env that installs the plugin, and it already carries\neverything else the suite needs -- gdal (the pin), viz (cleopatra), dev\n(pytest-benchmark), interop (xarray, for the `from_xarray` NetCDF fixture),\nlazy (zarr/h5py/kerchunk). So this is an env switch, not new dependencies,\nand it measures the lazy path rather than skipping it.\n\nThis also unblocks the tracking step: `Track results and alert on regression`\nis `skipped` on a failed run, so the gh-pages trend chart under `bench/` has\nnever received a datapoint and the regression alert has never been able to\nfire.",
          "timestamp": "2026-12-14T22:59:32Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/3376b807865b21a4c11fbc5d33277ec027319191"
        },
        "date": 1797289263143,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4319.798333516132,
            "unit": "iter/sec",
            "range": "stddev: 0.00001839915429620602",
            "extra": "mean: 231.49228801753873 usec\nrounds: 434"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 35.62357993725987,
            "unit": "iter/sec",
            "range": "stddev: 0.0022672018978603346",
            "extra": "mean: 28.071294399978797 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 45.38480721135122,
            "unit": "iter/sec",
            "range": "stddev: 0.00020565151616616837",
            "extra": "mean: 22.03380517500335 msec\nrounds: 40"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.4587268273809846,
            "unit": "iter/sec",
            "range": "stddev: 0.0027265387575532017",
            "extra": "mean: 289.12372960000994 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 6.04927252593659,
            "unit": "iter/sec",
            "range": "stddev: 0.0006734240846199527",
            "extra": "mean: 165.3091335714245 msec\nrounds: 7"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 111.35161131668141,
            "unit": "iter/sec",
            "range": "stddev: 0.015094598105488357",
            "extra": "mean: 8.980561557892711 msec\nrounds: 95"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.136076420030691,
            "unit": "iter/sec",
            "range": "stddev: 0.06870938931629411",
            "extra": "mean: 318.86978059999365 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.843924825112637,
            "unit": "iter/sec",
            "range": "stddev: 0.0033491412544563166",
            "extra": "mean: 260.15076919999274 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.0182122166713548,
            "unit": "iter/sec",
            "range": "stddev: 0.0012707202419600994",
            "extra": "mean: 331.32196420000355 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 92.77471738036367,
            "unit": "iter/sec",
            "range": "stddev: 0.0006540440507034757",
            "extra": "mean: 10.778798666668385 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 29.343704859289055,
            "unit": "iter/sec",
            "range": "stddev: 0.0004409642507327042",
            "extra": "mean: 34.0788596666736 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.882656797702129,
            "unit": "iter/sec",
            "range": "stddev: 0.0009733247137587197",
            "extra": "mean: 169.99121899999636 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 11.445024534241087,
            "unit": "iter/sec",
            "range": "stddev: 0.003610484431326969",
            "extra": "mean: 87.37421200000158 msec\nrounds: 11"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 135.32826851228202,
            "unit": "iter/sec",
            "range": "stddev: 0.001071264186398945",
            "extra": "mean: 7.389439109754387 msec\nrounds: 82"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 54.20032830575941,
            "unit": "iter/sec",
            "range": "stddev: 0.0005878112988913671",
            "extra": "mean: 18.450072744185544 msec\nrounds: 43"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 104.6618867396574,
            "unit": "iter/sec",
            "range": "stddev: 0.00031743141085545607",
            "extra": "mean: 9.55457646666989 msec\nrounds: 90"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 86.34948782510821,
            "unit": "iter/sec",
            "range": "stddev: 0.00016871867803849904",
            "extra": "mean: 11.580844602406845 msec\nrounds: 83"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 475.0363528903014,
            "unit": "iter/sec",
            "range": "stddev: 0.00006162932379018499",
            "extra": "mean: 2.1051020493813173 msec\nrounds: 324"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 247.53379159263486,
            "unit": "iter/sec",
            "range": "stddev: 0.00010303050399696858",
            "extra": "mean: 4.0398524725290645 msec\nrounds: 91"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 729.5878504206167,
            "unit": "iter/sec",
            "range": "stddev: 0.0005686508324213816",
            "extra": "mean: 1.3706368594590594 msec\nrounds: 370"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 662.2863471045154,
            "unit": "iter/sec",
            "range": "stddev: 0.00009187904229625841",
            "extra": "mean: 1.5099209041103636 msec\nrounds: 292"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 7862.232312164695,
            "unit": "iter/sec",
            "range": "stddev: 0.00003422648819229826",
            "extra": "mean: 127.19033988003233 usec\nrounds: 1171"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.361026074793138,
            "unit": "iter/sec",
            "range": "stddev: 0.0015433250346659824",
            "extra": "mean: 51.65015511765352 msec\nrounds: 17"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.6917787299163685,
            "unit": "iter/sec",
            "range": "stddev: 0.0018790705004034227",
            "extra": "mean: 175.69200199999577 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.926466292092288,
            "unit": "iter/sec",
            "range": "stddev: 0.004544558334116795",
            "extra": "mean: 254.68192659999434 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.51299947349814,
            "unit": "iter/sec",
            "range": "stddev: 0.0018264936815981143",
            "extra": "mean: 37.71734695652146 msec\nrounds: 23"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 356.52816850956924,
            "unit": "iter/sec",
            "range": "stddev: 0.00002075397717830042",
            "extra": "mean: 2.8048274675754263 msec\nrounds: 293"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 363.64813524954326,
            "unit": "iter/sec",
            "range": "stddev: 0.00005848475356763581",
            "extra": "mean: 2.749910980057077 msec\nrounds: 351"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 321.2942819796584,
            "unit": "iter/sec",
            "range": "stddev: 0.00005408528448041931",
            "extra": "mean: 3.112411443610165 msec\nrounds: 266"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 106.17635757700965,
            "unit": "iter/sec",
            "range": "stddev: 0.00007297676216253251",
            "extra": "mean: 9.418292573040102 msec\nrounds: 89"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 51.38998918138936,
            "unit": "iter/sec",
            "range": "stddev: 0.00022868549050937719",
            "extra": "mean: 19.45904282000015 msec\nrounds: 50"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 713.3685674421596,
            "unit": "iter/sec",
            "range": "stddev: 0.00002154961111996618",
            "extra": "mean: 1.4017999189193049 msec\nrounds: 185"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 18.08371275952424,
            "unit": "iter/sec",
            "range": "stddev: 0.0001761283436795898",
            "extra": "mean: 55.29837889475019 msec\nrounds: 19"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.582133868000689,
            "unit": "iter/sec",
            "range": "stddev: 0.0008784565950270684",
            "extra": "mean: 116.5211374444526 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 92.00197581466293,
            "unit": "iter/sec",
            "range": "stddev: 0.00017240313504067727",
            "extra": "mean: 10.869331784944382 msec\nrounds: 93"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0187381443699297,
            "unit": "iter/sec",
            "range": "stddev: 0.0498848497393636",
            "extra": "mean: 981.6065153999716 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 45.75512877028187,
            "unit": "iter/sec",
            "range": "stddev: 0.011201748558953829",
            "extra": "mean: 21.85547340540988 msec\nrounds: 37"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 277.48008992923366,
            "unit": "iter/sec",
            "range": "stddev: 0.000039627555885896815",
            "extra": "mean: 3.6038621735167813 msec\nrounds: 219"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 298.12857640298654,
            "unit": "iter/sec",
            "range": "stddev: 0.00008181310034098076",
            "extra": "mean: 3.3542574551735673 msec\nrounds: 290"
          }
        ]
      }
    ],
    "Benchmarks (ubuntu-latest)": [
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "id": "9176b09f525d5a5e7da338eddb15e50e12808e3a",
          "message": "ci(benchmarks): measure on all three runner OSes, and stop gating the probe\n\nBoth limits were softer than they looked.\n\nThe import-timing job was dispatch-only on a cost assumption I never measured.\nThe legs take 26s (ubuntu), 55s (windows) and 37s (macos) -- ~2 min of runner\ntime, against the 434 job-minutes of a full bundle run. It now runs on the same\ntriggers as the benchmark job, which closes a real gap: only this job reports\nwall clock AGAINST cpu, the measurement that separates a loader or filesystem\nstall from a code regression. It carries the same workflow_run guard, so a\nfailed or cancelled bundle still does not start it.\n\nThe suite was ubuntu-only with no stated reason -- `runs-on: ubuntu-latest`\nhardcoded, no comment. The real obstacle was never the runners but the chart:\ngithub-action-benchmark keys its history by `name`, so three OSes appending\n`test_crop` to one series would interleave three machines' timings and make the\ntrend and the 150% alert meaningless. Each leg now passes\n`name: Benchmarks (<os>)`, which renders as three separate charts on the same\n`bench/` page.\n\n- `max-parallel: 1` on the matrix. This is load-bearing: every leg pushes the\n  history to the same `gh-pages` ref, and three concurrent pushes would collide.\n  `fail-fast: false` so one OS failing still records the others.\n- `cache: ${{ !startsWith(matrix.os, 'windows') }}`, matching tests.yml -- the\n  Windows leg pays a cold pixi install to keep the repo inside its 10 GB Actions\n  budget (#1795).\n- The artifact name gains the OS: upload-artifact v4+ rejects a duplicate name,\n  so one name across three legs would have failed the second and third uploads.\n- `e2e` is locked for win-64, osx-arm64 and linux-64, checked in pixi.lock\n  before adding the legs, so every leg can actually install its environment.\n\nRenaming the series away from the default `Benchmark` orphans the single\ndatapoint recorded under that name. Nothing is lost: the suite only began\npassing on 2026-12-15, so there is no history behind it.\n\nVerified: actionlint clean and `SKIP=<lint.yml's set> pre-commit run --all-files`\nexits 0 with every hook passing.",
          "timestamp": "2026-12-15T17:30:48Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/9176b09f525d5a5e7da338eddb15e50e12808e3a"
        },
        "date": 1797355947047,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2884.3032101030476,
            "unit": "iter/sec",
            "range": "stddev: 0.00002040673419326608",
            "extra": "mean: 346.7041871663253 usec\nrounds: 374"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 29.734199213829235,
            "unit": "iter/sec",
            "range": "stddev: 0.0006733721981572321",
            "extra": "mean: 33.63130760000104 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 35.428498449664595,
            "unit": "iter/sec",
            "range": "stddev: 0.0006691899369153544",
            "extra": "mean: 28.225864593746763 msec\nrounds: 32"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.984144001516138,
            "unit": "iter/sec",
            "range": "stddev: 0.0010248330666968945",
            "extra": "mean: 335.1044719999891 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 4.7612048557222995,
            "unit": "iter/sec",
            "range": "stddev: 0.002436451155520443",
            "extra": "mean: 210.03087039998718 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 100.41366009759278,
            "unit": "iter/sec",
            "range": "stddev: 0.0007101723346608936",
            "extra": "mean: 9.958804399999888 msec\nrounds: 75"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.1079711170586335,
            "unit": "iter/sec",
            "range": "stddev: 0.06464709490977667",
            "extra": "mean: 474.38980160001165 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.534991481130707,
            "unit": "iter/sec",
            "range": "stddev: 0.07059007685992735",
            "extra": "mean: 394.4786432000001 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.5787032497154514,
            "unit": "iter/sec",
            "range": "stddev: 0.002868099860136938",
            "extra": "mean: 633.4312671999896 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 75.75333280570128,
            "unit": "iter/sec",
            "range": "stddev: 0.0003763792588547076",
            "extra": "mean: 13.200739333342426 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 22.77116984993615,
            "unit": "iter/sec",
            "range": "stddev: 0.0004951552415818013",
            "extra": "mean: 43.91517900002858 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.295549135691687,
            "unit": "iter/sec",
            "range": "stddev: 0.007121144773897246",
            "extra": "mean: 232.79910633334566 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.684745819766926,
            "unit": "iter/sec",
            "range": "stddev: 0.0031497117572763934",
            "extra": "mean: 115.14441766665742 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 97.46074559171801,
            "unit": "iter/sec",
            "range": "stddev: 0.0003432467020070448",
            "extra": "mean: 10.26054124590011 msec\nrounds: 61"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 42.62940148038371,
            "unit": "iter/sec",
            "range": "stddev: 0.0018762380359211956",
            "extra": "mean: 23.45798827272202 msec\nrounds: 33"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 69.07746680428401,
            "unit": "iter/sec",
            "range": "stddev: 0.0003853826786178798",
            "extra": "mean: 14.476500749995402 msec\nrounds: 64"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 57.68007684197507,
            "unit": "iter/sec",
            "range": "stddev: 0.0004625795212107322",
            "extra": "mean: 17.337008803571457 msec\nrounds: 56"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 326.14116736233825,
            "unit": "iter/sec",
            "range": "stddev: 0.00019912410536658185",
            "extra": "mean: 3.0661569285701797 msec\nrounds: 252"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 206.78083406447521,
            "unit": "iter/sec",
            "range": "stddev: 0.0002126189890836879",
            "extra": "mean: 4.836038139241644 msec\nrounds: 79"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 840.0279268640257,
            "unit": "iter/sec",
            "range": "stddev: 0.0005904748061453407",
            "extra": "mean: 1.1904366129030717 msec\nrounds: 465"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 423.9444559192718,
            "unit": "iter/sec",
            "range": "stddev: 0.00016496195087438236",
            "extra": "mean: 2.358799569230413 msec\nrounds: 195"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 5819.10596444648,
            "unit": "iter/sec",
            "range": "stddev: 0.00003321084135449404",
            "extra": "mean: 171.84770411636956 usec\nrounds: 1166"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.41221169999641,
            "unit": "iter/sec",
            "range": "stddev: 0.0031453110360965698",
            "extra": "mean: 60.9302401333404 msec\nrounds: 15"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.1118198058572695,
            "unit": "iter/sec",
            "range": "stddev: 0.0006011735717489905",
            "extra": "mean: 195.62504900000022 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.243975960970286,
            "unit": "iter/sec",
            "range": "stddev: 0.01240694088894716",
            "extra": "mean: 308.26369000000113 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 20.960935161041533,
            "unit": "iter/sec",
            "range": "stddev: 0.00014116433799716963",
            "extra": "mean: 47.70779511109898 msec\nrounds: 18"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 268.27938572565364,
            "unit": "iter/sec",
            "range": "stddev: 0.00008185512756995072",
            "extra": "mean: 3.7274574686204716 msec\nrounds: 239"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 276.99297165914203,
            "unit": "iter/sec",
            "range": "stddev: 0.000030070786082281446",
            "extra": "mean: 3.6101999051101035 msec\nrounds: 274"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 236.25129776285226,
            "unit": "iter/sec",
            "range": "stddev: 0.0002339174894056261",
            "extra": "mean: 4.232780981392934 msec\nrounds: 215"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 78.24396321285899,
            "unit": "iter/sec",
            "range": "stddev: 0.00023239357980147477",
            "extra": "mean: 12.780538701491226 msec\nrounds: 67"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 44.84153490921267,
            "unit": "iter/sec",
            "range": "stddev: 0.0015414395165593146",
            "extra": "mean: 22.300753130431996 msec\nrounds: 46"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 612.9325247026668,
            "unit": "iter/sec",
            "range": "stddev: 0.000032354988264757595",
            "extra": "mean: 1.631500955974068 msec\nrounds: 159"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.910046674526537,
            "unit": "iter/sec",
            "range": "stddev: 0.0003075091218094698",
            "extra": "mean: 67.06887120001284 msec\nrounds: 15"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.055910017574543,
            "unit": "iter/sec",
            "range": "stddev: 0.0004316301483345763",
            "extra": "mean: 141.72516337499275 msec\nrounds: 8"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 84.55824789988857,
            "unit": "iter/sec",
            "range": "stddev: 0.0003404927434982596",
            "extra": "mean: 11.82616746250389 msec\nrounds: 80"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.805013259486908,
            "unit": "iter/sec",
            "range": "stddev: 0.09283588012903263",
            "extra": "mean: 1.2422155637999936 sec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 33.61721768742748,
            "unit": "iter/sec",
            "range": "stddev: 0.015323217853629395",
            "extra": "mean: 29.7466616451721 msec\nrounds: 31"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 227.26841275103544,
            "unit": "iter/sec",
            "range": "stddev: 0.000350214323113715",
            "extra": "mean: 4.400083530725692 msec\nrounds: 179"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 269.63853181515725,
            "unit": "iter/sec",
            "range": "stddev: 0.00013171616739621208",
            "extra": "mean: 3.7086687620948795 msec\nrounds: 248"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d6523c77bdb1625269d1c0d06192011428acd272",
          "message": "feat(ugrid): add neighbour_lists, boundary_vertex_mask, aspect_ratios and laplacian_smooth to Mesh2d (#1833)\n\nFour topology operations that follow from a topology Mesh2d already\nholds, so downstream packages stop carrying a parallel triangle-mesh\ntype to get them.\n\n- neighbour_lists() gives the per-node 1-ring as a list of lists\n- boundary_vertex_mask() gives a boolean (n_node,) mask, True where a\n  node is an endpoint of an edge with a face on only one side\n- aspect_ratios() gives per-triangle circumradius / (2 * inradius):\n  equilateral scores 1.0, a degenerate triangle inf, and a face that is\n  not a triangle is refused by name\n- laplacian_smooth(n_iterations, relaxation, hold_boundary) relaxes\n  each interior node toward its 1-ring centroid and returns a new mesh,\n  sharing no array with the receiver\n\nThe numerics follow digital-rivers' interop.Mesh, whose tests are the\noracle: equilateral 1.0, the 3-4-5 right triangle 1.25, collinear inf.\n\nThe 1-ring and the boundary are read from graph.node_node_connectivity\nand graph.exterior_edges rather than derived a second time, so\nds.topology and ds.mesh cannot answer one question two ways -- on a mesh\ndeclaring an edge no face implies, a face-derived reading called that\nnode isolated while the graph family called it adjacent. Smoothing is\nvectorized over a padded ring table, takes the longitude centroid\ncircularly so a ring straddling the +/-180 seam does not collapse toward\nlongitude 0, carries every connectivity table forward as a detached\ncopy, and recomputes stored edge centres as the midpoints of their moved\nnodes, indexed by the edge table the result actually carries.\n\nVertical smoothing is deliberately absent. Mesh2d holds no vertical\ncoordinate, and Mesh3d is not an alternative home: it models polyhedral\ncells with no faces, so a triangle quality measure does not apply to it.\nA triangle surface carrying a per-node elevation is a type this package\ndoes not have, and adding one is a separate design question.\n\nCloses #1829\nRefs serapeum-org/digital-rivers#109",
          "timestamp": "2026-12-16T17:29:40Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/d6523c77bdb1625269d1c0d06192011428acd272"
        },
        "date": 1797450918905,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5149.247554228698,
            "unit": "iter/sec",
            "range": "stddev: 0.000027004202298037372",
            "extra": "mean: 194.20313151943404 usec\nrounds: 441"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 38.16889373636948,
            "unit": "iter/sec",
            "range": "stddev: 0.0011164135717731435",
            "extra": "mean: 26.19934460000195 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 38.87913199791837,
            "unit": "iter/sec",
            "range": "stddev: 0.0001370290217273217",
            "extra": "mean: 25.720738828571093 msec\nrounds: 35"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.9536838493943685,
            "unit": "iter/sec",
            "range": "stddev: 0.0001311555411324198",
            "extra": "mean: 252.9286705999979 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 6.442689155259721,
            "unit": "iter/sec",
            "range": "stddev: 0.0005673728940066995",
            "extra": "mean: 155.21469000000008 msec\nrounds: 7"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 119.04739993415525,
            "unit": "iter/sec",
            "range": "stddev: 0.010361246300921712",
            "extra": "mean: 8.40001546067446 msec\nrounds: 89"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.8184157141950537,
            "unit": "iter/sec",
            "range": "stddev: 0.04413313201912797",
            "extra": "mean: 261.8887189999967 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.405911210514048,
            "unit": "iter/sec",
            "range": "stddev: 0.043972236092866664",
            "extra": "mean: 226.9678058000011 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.2791596634992133,
            "unit": "iter/sec",
            "range": "stddev: 0.0002474257544356967",
            "extra": "mean: 304.9561786000055 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 106.48936613165404,
            "unit": "iter/sec",
            "range": "stddev: 0.0006865228661817152",
            "extra": "mean: 9.39060899999807 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 37.05404118228103,
            "unit": "iter/sec",
            "range": "stddev: 0.001609415673056821",
            "extra": "mean: 26.987609666666874 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 6.707049888568495,
            "unit": "iter/sec",
            "range": "stddev: 0.0010100962671755285",
            "extra": "mean: 149.09684833333378 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.868031771578773,
            "unit": "iter/sec",
            "range": "stddev: 0.0031912732445249113",
            "extra": "mean: 92.01298091666625 msec\nrounds: 12"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 125.67554850676451,
            "unit": "iter/sec",
            "range": "stddev: 0.00007044385917702174",
            "extra": "mean: 7.956997298851452 msec\nrounds: 87"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 59.297736110720145,
            "unit": "iter/sec",
            "range": "stddev: 0.0010466832350842622",
            "extra": "mean: 16.864050225000327 msec\nrounds: 40"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 111.40836388904341,
            "unit": "iter/sec",
            "range": "stddev: 0.00023633944285367435",
            "extra": "mean: 8.97598676698946 msec\nrounds: 103"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 93.60574081472232,
            "unit": "iter/sec",
            "range": "stddev: 0.00007851853398429285",
            "extra": "mean: 10.683105451612642 msec\nrounds: 93"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 370.4695372039443,
            "unit": "iter/sec",
            "range": "stddev: 0.00003634887675428934",
            "extra": "mean: 2.699277267295253 msec\nrounds: 318"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 242.17828403728575,
            "unit": "iter/sec",
            "range": "stddev: 0.0001233644043971242",
            "extra": "mean: 4.12918938613852 msec\nrounds: 101"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 830.328908261839,
            "unit": "iter/sec",
            "range": "stddev: 0.00020788780830974867",
            "extra": "mean: 1.2043420264547218 msec\nrounds: 567"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 532.6884905518905,
            "unit": "iter/sec",
            "range": "stddev: 0.0003157745682365344",
            "extra": "mean: 1.877269769737192 msec\nrounds: 304"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4085.154126689292,
            "unit": "iter/sec",
            "range": "stddev: 0.000016367292187425985",
            "extra": "mean: 244.78880575564094 usec\nrounds: 1251"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.749721175630018,
            "unit": "iter/sec",
            "range": "stddev: 0.0005010426703544583",
            "extra": "mean: 50.63362622222437 msec\nrounds: 18"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.890087220480217,
            "unit": "iter/sec",
            "range": "stddev: 0.0009123654588875164",
            "extra": "mean: 169.77677283333512 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.422673658419588,
            "unit": "iter/sec",
            "range": "stddev: 0.003210809710060478",
            "extra": "mean: 226.10757139999862 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 27.868120085472622,
            "unit": "iter/sec",
            "range": "stddev: 0.00047425387957413103",
            "extra": "mean: 35.88329592857217 msec\nrounds: 28"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 349.0235636151349,
            "unit": "iter/sec",
            "range": "stddev: 0.000025469983799891768",
            "extra": "mean: 2.865136066006967 msec\nrounds: 303"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 356.3392728956407,
            "unit": "iter/sec",
            "range": "stddev: 0.000038452447474846704",
            "extra": "mean: 2.8063143079176256 msec\nrounds: 341"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 306.5779881244847,
            "unit": "iter/sec",
            "range": "stddev: 0.000031159121135307234",
            "extra": "mean: 3.261812780876996 msec\nrounds: 251"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 106.89770811690065,
            "unit": "iter/sec",
            "range": "stddev: 0.000052146851923117356",
            "extra": "mean: 9.354737511363902 msec\nrounds: 88"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 49.14330571920836,
            "unit": "iter/sec",
            "range": "stddev: 0.0008072705489829783",
            "extra": "mean: 20.348651466666308 msec\nrounds: 45"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 626.5082271909239,
            "unit": "iter/sec",
            "range": "stddev: 0.006713887213394726",
            "extra": "mean: 1.596148233333985 msec\nrounds: 210"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 21.036422638862845,
            "unit": "iter/sec",
            "range": "stddev: 0.0016648010285468908",
            "extra": "mean: 47.53659960000007 msec\nrounds: 20"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 10.012376508862706,
            "unit": "iter/sec",
            "range": "stddev: 0.0031248503433903216",
            "extra": "mean: 99.87638789999806 msec\nrounds: 10"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 109.28337470213108,
            "unit": "iter/sec",
            "range": "stddev: 0.0003070123905411563",
            "extra": "mean: 9.150522691357732 msec\nrounds: 81"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.2934771835661611,
            "unit": "iter/sec",
            "range": "stddev: 0.019853761743928788",
            "extra": "mean: 773.1098876000004 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 55.6920140134744,
            "unit": "iter/sec",
            "range": "stddev: 0.004602719666611232",
            "extra": "mean: 17.955895790697298 msec\nrounds: 43"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 279.27373468924606,
            "unit": "iter/sec",
            "range": "stddev: 0.00009226783505542562",
            "extra": "mean: 3.5807162500001 msec\nrounds: 228"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 391.2175864623137,
            "unit": "iter/sec",
            "range": "stddev: 0.0001043159782435196",
            "extra": "mean: 2.556122307902257 msec\nrounds: 367"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4",
          "message": "refactor(ugrid)!: give MeshDataset the raster bounding-box surface and make it a SpatialObject (#1867)\n\nMeasuring it found a larger consequence than the issue recorded.\n`pyramids.base.protocols.SpatialObject` is the contract Dataset and\nFeatureCollection both satisfy so callers can write utilities taking either,\nand its members are exactly epsg, plot, read_file, top_left_corner and\ntotal_bounds. MeshDataset carried two of the five, so\n`isinstance(mesh, SpatialObject)` was False while NetCDFBase was True.\n\nThe mesh now follows the shape Dataset already settled on -- one private box\nhelper, with total_bounds, top_left_corner and bounds all derived from it so\nthe three cannot drift:\n\n- total_bounds returns the canonical `[minx, miny, maxx, maxy]` ndarray\n- top_left_corner returns the NW corner `[minx, maxy]`\n- plot is a flat facade over glyph.plot, as Dataset keeps one over its own\n  engine, because a runtime_checkable protocol resolves attributes on the\n  object itself\n- bounds returns a one-row GeoDataFrame whose polygon carries the mesh CRS\n- time_values is renamed time_stamp, the old name kept as a deprecated alias\n\nEvery consumer was enumerated and migrated rather than left to break, several\noutside the ugrid tree: cli_ugrid.py built `pyramids mesh info --json` with\n`[float(v) for v in bounds]`, and iterating a GeoDataFrame yields column\nnames, so that raised ValueError on every invocation; four example notebooks\nthe nbval CI step executes on every matrix leg; tests under tests/netcdf/ugrid,\ntests/cli and tests/netcdf/samples; engines/glyph.py, engines/selection.py and\nthe summary line. Mesh2d.bounds and raster Dataset.bounds receivers are\ndeliberately untouched -- several notebooks and tests bind `mesh = ds.mesh`,\na Mesh2d, whose tuple is unchanged.\n\nThe parity guard gains the sweep #1855 asked for by name: it compared\nparameter names, and a property has none, so a shared name could return\nincompatible types with nothing failing. PROPERTY_RETURN_DIVERGENCE records\nthe thirteen shared properties that legitimately differ -- ten parallel engine\nand metadata types, three real and belonging to the other class -- and the\nsweep fails if MeshDataset.bounds is annotated back to tuple. The rename also\nturned a naming divergence into a semantic one, since the two classes'\ntime_stamp return different element types; that is pinned rather than aligned,\nbecause #1381 made the mesh's decoded objects deliberate.\n\nDocs carry both breaks: a docs/migration.md entry under netcdf -> unreleased\nwith before/after snippets, and the UGRID reference pages, whose decoded-dates\nadmonition was written entirely around the old name.\n\nBREAKING CHANGE: MeshDataset.bounds now returns a geopandas.GeoDataFrame with\na single polygon instead of an (xmin, ymin, xmax, ymax) tuple, matching\nDataset.bounds and the geopandas convention. Callers wanting the four numbers\nshould use MeshDataset.total_bounds, which returns them as a NumPy array and\nis the SpatialObject member. Mesh2d.bounds is unchanged. Separately,\nMeshDataset.time_values is deprecated in favour of MeshDataset.time_stamp,\nwhich matches NetCDFBase.time_stamp; the old name still returns the same value\nbut emits a DeprecationWarning. Note that NetCDFBase.get_time_values is\nunrelated -- it returns the raw, undecoded offsets, which is why the mesh's\nuse of that word for the parsed stamps was the collision this removes.\n\nCloses #1855",
          "timestamp": "2026-12-21T14:55:21Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4"
        },
        "date": 1797875611206,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7722.685954777625,
            "unit": "iter/sec",
            "range": "stddev: 0.00001282350375952875",
            "extra": "mean: 129.48862686580594 usec\nrounds: 469"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 42.36183784020769,
            "unit": "iter/sec",
            "range": "stddev: 0.0006317517085585712",
            "extra": "mean: 23.606152399999303 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 56.88070293869806,
            "unit": "iter/sec",
            "range": "stddev: 0.0008638923727004055",
            "extra": "mean: 17.58065474468078 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.9687297433553264,
            "unit": "iter/sec",
            "range": "stddev: 0.017007525855426153",
            "extra": "mean: 251.96979000000113 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 7.282775244904865,
            "unit": "iter/sec",
            "range": "stddev: 0.0019352828986911427",
            "extra": "mean: 137.31029262500095 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 127.94170845495997,
            "unit": "iter/sec",
            "range": "stddev: 0.017572715127152166",
            "extra": "mean: 7.816059454544766 msec\nrounds: 99"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.7157452532883384,
            "unit": "iter/sec",
            "range": "stddev: 0.07848121761301664",
            "extra": "mean: 269.12501580000026 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.400284270391337,
            "unit": "iter/sec",
            "range": "stddev: 0.07413009817306208",
            "extra": "mean: 227.25804483333198 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 4.450823316946848,
            "unit": "iter/sec",
            "range": "stddev: 0.0017549245449854116",
            "extra": "mean: 224.6775323999998 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 98.20825584432257,
            "unit": "iter/sec",
            "range": "stddev: 0.0004906016691876709",
            "extra": "mean: 10.182443333330108 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 31.66895854920016,
            "unit": "iter/sec",
            "range": "stddev: 0.0004100552992891646",
            "extra": "mean: 31.576661999996723 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.473986636571671,
            "unit": "iter/sec",
            "range": "stddev: 0.017320792268662465",
            "extra": "mean: 182.68221433333545 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.857579334934288,
            "unit": "iter/sec",
            "range": "stddev: 0.04849549019756663",
            "extra": "mean: 92.10156049999999 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 149.21906961717315,
            "unit": "iter/sec",
            "range": "stddev: 0.0013082628937161943",
            "extra": "mean: 6.701556326316306 msec\nrounds: 95"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 69.4361990848991,
            "unit": "iter/sec",
            "range": "stddev: 0.000841446546482313",
            "extra": "mean: 14.4017099607844 msec\nrounds: 51"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 113.94205050744218,
            "unit": "iter/sec",
            "range": "stddev: 0.0019138082903384806",
            "extra": "mean: 8.776391117646988 msec\nrounds: 102"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 98.48928933329722,
            "unit": "iter/sec",
            "range": "stddev: 0.0017260827031221153",
            "extra": "mean: 10.153388320387853 msec\nrounds: 103"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 501.6794667272655,
            "unit": "iter/sec",
            "range": "stddev: 0.0006114483925225346",
            "extra": "mean: 1.9933046224186866 msec\nrounds: 339"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 267.7030283220826,
            "unit": "iter/sec",
            "range": "stddev: 0.00012205070542808595",
            "extra": "mean: 3.7354825840702337 msec\nrounds: 113"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 1055.32447122297,
            "unit": "iter/sec",
            "range": "stddev: 0.00004795265792060055",
            "extra": "mean: 947.5758662557528 usec\nrounds: 486"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 887.7221268713616,
            "unit": "iter/sec",
            "range": "stddev: 0.00009781024447512303",
            "extra": "mean: 1.1264786240310853 msec\nrounds: 258"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 9220.363042461155,
            "unit": "iter/sec",
            "range": "stddev: 0.000006825154457408626",
            "extra": "mean: 108.4555993505733 usec\nrounds: 1540"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 21.485050489280518,
            "unit": "iter/sec",
            "range": "stddev: 0.000746537130667473",
            "extra": "mean: 46.543991157895 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 6.797371279794328,
            "unit": "iter/sec",
            "range": "stddev: 0.0004293746607841632",
            "extra": "mean: 147.11569500000263 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.866982198378962,
            "unit": "iter/sec",
            "range": "stddev: 0.0016675798615737457",
            "extra": "mean: 205.46613059999856 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 30.382347475062005,
            "unit": "iter/sec",
            "range": "stddev: 0.0016022513348463638",
            "extra": "mean: 32.91384909677587 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 405.70953436683783,
            "unit": "iter/sec",
            "range": "stddev: 0.00006899900742762973",
            "extra": "mean: 2.4648175980400095 msec\nrounds: 306"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 423.4853373929534,
            "unit": "iter/sec",
            "range": "stddev: 0.00005856893455234475",
            "extra": "mean: 2.3613568445041504 msec\nrounds: 373"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 280.04788851014064,
            "unit": "iter/sec",
            "range": "stddev: 0.001399161674245858",
            "extra": "mean: 3.5708178530465506 msec\nrounds: 279"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 109.1863901589251,
            "unit": "iter/sec",
            "range": "stddev: 0.00012254371937907128",
            "extra": "mean: 9.158650620690551 msec\nrounds: 87"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 60.668735312307426,
            "unit": "iter/sec",
            "range": "stddev: 0.0008147526008058215",
            "extra": "mean: 16.482954438595943 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 874.4697672335411,
            "unit": "iter/sec",
            "range": "stddev: 0.0003593117522510457",
            "extra": "mean: 1.1435501117020712 msec\nrounds: 188"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 22.594957482356804,
            "unit": "iter/sec",
            "range": "stddev: 0.0005240516219552357",
            "extra": "mean: 44.257662391303306 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 11.370504632972972,
            "unit": "iter/sec",
            "range": "stddev: 0.0007282537224916434",
            "extra": "mean: 87.94684425000199 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 109.84642865118317,
            "unit": "iter/sec",
            "range": "stddev: 0.00048548407150184796",
            "extra": "mean: 9.103618681818919 msec\nrounds: 110"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.177101744928591,
            "unit": "iter/sec",
            "range": "stddev: 0.04008256241889764",
            "extra": "mean: 849.5442337999975 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 51.94717588652091,
            "unit": "iter/sec",
            "range": "stddev: 0.012396620603104964",
            "extra": "mean: 19.2503246410259 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 328.09989293653445,
            "unit": "iter/sec",
            "range": "stddev: 0.00007801382563081036",
            "extra": "mean: 3.0478522594136708 msec\nrounds: 239"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 428.56281975669197,
            "unit": "iter/sec",
            "range": "stddev: 0.00003954195288959671",
            "extra": "mean: 2.3333802044884115 msec\nrounds: 401"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4",
          "message": "refactor(ugrid)!: give MeshDataset the raster bounding-box surface and make it a SpatialObject (#1867)\n\nMeasuring it found a larger consequence than the issue recorded.\n`pyramids.base.protocols.SpatialObject` is the contract Dataset and\nFeatureCollection both satisfy so callers can write utilities taking either,\nand its members are exactly epsg, plot, read_file, top_left_corner and\ntotal_bounds. MeshDataset carried two of the five, so\n`isinstance(mesh, SpatialObject)` was False while NetCDFBase was True.\n\nThe mesh now follows the shape Dataset already settled on -- one private box\nhelper, with total_bounds, top_left_corner and bounds all derived from it so\nthe three cannot drift:\n\n- total_bounds returns the canonical `[minx, miny, maxx, maxy]` ndarray\n- top_left_corner returns the NW corner `[minx, maxy]`\n- plot is a flat facade over glyph.plot, as Dataset keeps one over its own\n  engine, because a runtime_checkable protocol resolves attributes on the\n  object itself\n- bounds returns a one-row GeoDataFrame whose polygon carries the mesh CRS\n- time_values is renamed time_stamp, the old name kept as a deprecated alias\n\nEvery consumer was enumerated and migrated rather than left to break, several\noutside the ugrid tree: cli_ugrid.py built `pyramids mesh info --json` with\n`[float(v) for v in bounds]`, and iterating a GeoDataFrame yields column\nnames, so that raised ValueError on every invocation; four example notebooks\nthe nbval CI step executes on every matrix leg; tests under tests/netcdf/ugrid,\ntests/cli and tests/netcdf/samples; engines/glyph.py, engines/selection.py and\nthe summary line. Mesh2d.bounds and raster Dataset.bounds receivers are\ndeliberately untouched -- several notebooks and tests bind `mesh = ds.mesh`,\na Mesh2d, whose tuple is unchanged.\n\nThe parity guard gains the sweep #1855 asked for by name: it compared\nparameter names, and a property has none, so a shared name could return\nincompatible types with nothing failing. PROPERTY_RETURN_DIVERGENCE records\nthe thirteen shared properties that legitimately differ -- ten parallel engine\nand metadata types, three real and belonging to the other class -- and the\nsweep fails if MeshDataset.bounds is annotated back to tuple. The rename also\nturned a naming divergence into a semantic one, since the two classes'\ntime_stamp return different element types; that is pinned rather than aligned,\nbecause #1381 made the mesh's decoded objects deliberate.\n\nDocs carry both breaks: a docs/migration.md entry under netcdf -> unreleased\nwith before/after snippets, and the UGRID reference pages, whose decoded-dates\nadmonition was written entirely around the old name.\n\nBREAKING CHANGE: MeshDataset.bounds now returns a geopandas.GeoDataFrame with\na single polygon instead of an (xmin, ymin, xmax, ymax) tuple, matching\nDataset.bounds and the geopandas convention. Callers wanting the four numbers\nshould use MeshDataset.total_bounds, which returns them as a NumPy array and\nis the SpatialObject member. Mesh2d.bounds is unchanged. Separately,\nMeshDataset.time_values is deprecated in favour of MeshDataset.time_stamp,\nwhich matches NetCDFBase.time_stamp; the old name still returns the same value\nbut emits a DeprecationWarning. Note that NetCDFBase.get_time_values is\nunrelated -- it returns the raw, undecoded offsets, which is why the mesh's\nuse of that word for the parsed stamps was the collision this removes.\n\nCloses #1855",
          "timestamp": "2026-12-21T14:55:21Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4"
        },
        "date": 1797876087698,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2771.9346972512726,
            "unit": "iter/sec",
            "range": "stddev: 0.000038969623399713306",
            "extra": "mean: 360.7588595040235 usec\nrounds: 363"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 25.877305880146256,
            "unit": "iter/sec",
            "range": "stddev: 0.0029722178806975493",
            "extra": "mean: 38.64389920000235 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 34.521733618260456,
            "unit": "iter/sec",
            "range": "stddev: 0.0010355800381724762",
            "extra": "mean: 28.967259033336745 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.9171639607121302,
            "unit": "iter/sec",
            "range": "stddev: 0.0015046412338652405",
            "extra": "mean: 342.7986953999948 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.697670422700621,
            "unit": "iter/sec",
            "range": "stddev: 0.0008180306529491656",
            "extra": "mean: 212.8714682000009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 93.68779174149854,
            "unit": "iter/sec",
            "range": "stddev: 0.0005518322395138638",
            "extra": "mean: 10.67374928378267 msec\nrounds: 74"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.0659445534859113,
            "unit": "iter/sec",
            "range": "stddev: 0.06832733701434959",
            "extra": "mean: 484.0400960000011 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.5824907658071123,
            "unit": "iter/sec",
            "range": "stddev: 0.06778679936965067",
            "extra": "mean: 387.22306900000376 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.6580930747155087,
            "unit": "iter/sec",
            "range": "stddev: 0.004455465427171418",
            "extra": "mean: 603.102452600001 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 70.28868311905642,
            "unit": "iter/sec",
            "range": "stddev: 0.0002758523965131039",
            "extra": "mean: 14.227041333327861 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 22.378445820963606,
            "unit": "iter/sec",
            "range": "stddev: 0.0016178111695981097",
            "extra": "mean: 44.68585566667116 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.350725170605027,
            "unit": "iter/sec",
            "range": "stddev: 0.007885428431997896",
            "extra": "mean: 229.84674066666835 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.926567918849221,
            "unit": "iter/sec",
            "range": "stddev: 0.0038463866378000353",
            "extra": "mean: 112.02513766667404 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 87.16693851776387,
            "unit": "iter/sec",
            "range": "stddev: 0.0016920465521732167",
            "extra": "mean: 11.472239555553609 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 41.22633865825953,
            "unit": "iter/sec",
            "range": "stddev: 0.0012667646809936396",
            "extra": "mean: 24.256337878785995 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 64.21959016298521,
            "unit": "iter/sec",
            "range": "stddev: 0.0007154232702326648",
            "extra": "mean: 15.57157243548369 msec\nrounds: 62"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 54.01542975696273,
            "unit": "iter/sec",
            "range": "stddev: 0.0007931988640255045",
            "extra": "mean: 18.513228618181962 msec\nrounds: 55"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 299.626556035565,
            "unit": "iter/sec",
            "range": "stddev: 0.0002773124746477775",
            "extra": "mean: 3.337487882353466 msec\nrounds: 221"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 185.58919783272097,
            "unit": "iter/sec",
            "range": "stddev: 0.00022614153585201826",
            "extra": "mean: 5.38824463749954 msec\nrounds: 80"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 719.7493455051988,
            "unit": "iter/sec",
            "range": "stddev: 0.00029519185888792745",
            "extra": "mean: 1.3893725728893727 msec\nrounds: 391"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 393.2862455945641,
            "unit": "iter/sec",
            "range": "stddev: 0.0007242117797230887",
            "extra": "mean: 2.542677276923874 msec\nrounds: 260"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6047.004541402757,
            "unit": "iter/sec",
            "range": "stddev: 0.000010828533358953381",
            "extra": "mean: 165.37113427866294 usec\nrounds: 1199"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.48930504499272,
            "unit": "iter/sec",
            "range": "stddev: 0.0012049683230316896",
            "extra": "mean: 60.64536966666576 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.093937989658873,
            "unit": "iter/sec",
            "range": "stddev: 0.0018306580106913282",
            "extra": "mean: 196.31177333333957 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.249198891330351,
            "unit": "iter/sec",
            "range": "stddev: 0.0037842910255357957",
            "extra": "mean: 307.76817100000926 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 20.694251151516475,
            "unit": "iter/sec",
            "range": "stddev: 0.0020453589559817544",
            "extra": "mean: 48.32259899999909 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 249.86319776359124,
            "unit": "iter/sec",
            "range": "stddev: 0.0001837103353010932",
            "extra": "mean: 4.002190034188839 msec\nrounds: 234"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 258.92071875435386,
            "unit": "iter/sec",
            "range": "stddev: 0.00012134840806402516",
            "extra": "mean: 3.86218609623408 msec\nrounds: 239"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 222.28251017858267,
            "unit": "iter/sec",
            "range": "stddev: 0.00027096713135123175",
            "extra": "mean: 4.4987795000002295 msec\nrounds: 204"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 77.74589497387181,
            "unit": "iter/sec",
            "range": "stddev: 0.00015317456408365978",
            "extra": "mean: 12.862415441176305 msec\nrounds: 68"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 43.60734995817863,
            "unit": "iter/sec",
            "range": "stddev: 0.0023139572745003493",
            "extra": "mean: 22.93191402272883 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 612.9265602748789,
            "unit": "iter/sec",
            "range": "stddev: 0.00005309144999065315",
            "extra": "mean: 1.6315168322148261 msec\nrounds: 149"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 13.73615039146028,
            "unit": "iter/sec",
            "range": "stddev: 0.0027166753724949073",
            "extra": "mean: 72.80060071427995 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.652894193592269,
            "unit": "iter/sec",
            "range": "stddev: 0.003363381649553417",
            "extra": "mean: 150.31052214285165 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 78.16859286304718,
            "unit": "iter/sec",
            "range": "stddev: 0.00023342977467012257",
            "extra": "mean: 12.792861728392868 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8409453991127677,
            "unit": "iter/sec",
            "range": "stddev: 0.042230015819743554",
            "extra": "mean: 1.1891378454000006 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 34.43963059126253,
            "unit": "iter/sec",
            "range": "stddev: 0.013558759675104995",
            "extra": "mean: 29.036316093753456 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 231.5492057051516,
            "unit": "iter/sec",
            "range": "stddev: 0.00011942584521569412",
            "extra": "mean: 4.3187364731165285 msec\nrounds: 186"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 267.09801490429,
            "unit": "iter/sec",
            "range": "stddev: 0.00010710882474376783",
            "extra": "mean: 3.7439439613893537 msec\nrounds: 259"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "175389f4d3a5f9afc70b13e8cb300c045348cd23",
          "message": "feat(netcdf): expose 2-D curvilinear coordinates publicly (#1878)\n\nAdd `curvilinear_coords()`, which returns the 2-D `(lon, lat)` arrays\nof a curvilinear variable, cell for cell with `read_array()`. It returns\n`None` on a regular grid and raises `ValueError` on a container. `lon`\nand `lat` stay 1-D, so existing callers are unaffected.\n\nThe arrays are the pair `crop` and `plot` already resolve, so a\ndownstream package no longer needs private helpers to drape a\ncurvilinear field.\n\nFixes in the shared coordinate handling:\n\n- Unpack 2-D coordinates stored as scaled integers. They were read as\n  stored counts, so a crop box never overlapped the grid and plots were\n  drawn on the counts. Fill values in packed coordinates become `NaN`.\n- Draw a cell with a missing coordinate as a blank instead of failing\n  the whole plot. Gaps are filled before the longitude is unwrapped, so\n  a gap beside the 0/360 seam does not shift the rest of its row.\n- Attribute the deprecation warning for model-specific coordinate names\n  to the caller's line instead of a fixed stack depth.\n\nCloses #1857",
          "timestamp": "2026-12-22T17:14:26Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/175389f4d3a5f9afc70b13e8cb300c045348cd23"
        },
        "date": 1797976778422,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5325.588568352938,
            "unit": "iter/sec",
            "range": "stddev: 0.00002373564989767538",
            "extra": "mean: 187.77267285393648 usec\nrounds: 431"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 34.51650028504712,
            "unit": "iter/sec",
            "range": "stddev: 0.001900088094987335",
            "extra": "mean: 28.971651000006204 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 38.1253089788226,
            "unit": "iter/sec",
            "range": "stddev: 0.00022344246733199097",
            "extra": "mean: 26.22929562499987 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.7933252672873006,
            "unit": "iter/sec",
            "range": "stddev: 0.0009850838399911637",
            "extra": "mean: 263.62094720000755 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.437947904877909,
            "unit": "iter/sec",
            "range": "stddev: 0.0004257987971373963",
            "extra": "mean: 155.3289984285706 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 119.60897206037072,
            "unit": "iter/sec",
            "range": "stddev: 0.012339341712259682",
            "extra": "mean: 8.360576826086808 msec\nrounds: 92"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.647315006043708,
            "unit": "iter/sec",
            "range": "stddev: 0.05439760609158234",
            "extra": "mean: 274.17428940000264 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.124959806494843,
            "unit": "iter/sec",
            "range": "stddev: 0.05581359940088878",
            "extra": "mean: 242.4266045999957 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.2536154322723,
            "unit": "iter/sec",
            "range": "stddev: 0.0006939074782136862",
            "extra": "mean: 307.35039859999915 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 103.84017225296138,
            "unit": "iter/sec",
            "range": "stddev: 0.0005570358005997772",
            "extra": "mean: 9.630184333322708 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 34.96437805853339,
            "unit": "iter/sec",
            "range": "stddev: 0.000837057702667491",
            "extra": "mean: 28.60053733333719 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 6.184040240902021,
            "unit": "iter/sec",
            "range": "stddev: 0.002283438769177286",
            "extra": "mean: 161.70658033333515 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.70704344923906,
            "unit": "iter/sec",
            "range": "stddev: 0.005926097625614021",
            "extra": "mean: 93.39646418181567 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 124.05998335554288,
            "unit": "iter/sec",
            "range": "stddev: 0.00009954463569731635",
            "extra": "mean: 8.06061691249873 msec\nrounds: 80"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 55.26622855086341,
            "unit": "iter/sec",
            "range": "stddev: 0.000846194092511595",
            "extra": "mean: 18.094232702701355 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 110.2931232653677,
            "unit": "iter/sec",
            "range": "stddev: 0.00008575839821203938",
            "extra": "mean: 9.066748409998127 msec\nrounds: 100"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 92.62209630986086,
            "unit": "iter/sec",
            "range": "stddev: 0.00005711929349286224",
            "extra": "mean: 10.796559782609203 msec\nrounds: 92"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 373.36625713006475,
            "unit": "iter/sec",
            "range": "stddev: 0.00003157386985205362",
            "extra": "mean: 2.678335229558902 msec\nrounds: 318"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 239.02547009956393,
            "unit": "iter/sec",
            "range": "stddev: 0.00014700787383007855",
            "extra": "mean: 4.183654568625925 msec\nrounds: 102"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 837.7562313928395,
            "unit": "iter/sec",
            "range": "stddev: 0.00021691537801006805",
            "extra": "mean: 1.1936646515149363 msec\nrounds: 528"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 536.426223655681,
            "unit": "iter/sec",
            "range": "stddev: 0.00030030095225940917",
            "extra": "mean: 1.8641892508258056 msec\nrounds: 303"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4287.781239846375,
            "unit": "iter/sec",
            "range": "stddev: 0.000016911783198349166",
            "extra": "mean: 233.22085341178195 usec\nrounds: 1187"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 18.792172689242182,
            "unit": "iter/sec",
            "range": "stddev: 0.0010370021775221476",
            "extra": "mean: 53.213644666668195 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.777841586548408,
            "unit": "iter/sec",
            "range": "stddev: 0.0005721786107314473",
            "extra": "mean: 173.07501166666364 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.264177456828605,
            "unit": "iter/sec",
            "range": "stddev: 0.0020753446877155844",
            "extra": "mean: 234.51181620000625 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 27.10256804260326,
            "unit": "iter/sec",
            "range": "stddev: 0.0002463229660594096",
            "extra": "mean: 36.896872592592445 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 347.9026390279665,
            "unit": "iter/sec",
            "range": "stddev: 0.000050496848053742166",
            "extra": "mean: 2.8743673885141585 msec\nrounds: 296"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 357.458237585598,
            "unit": "iter/sec",
            "range": "stddev: 0.000019965005543964853",
            "extra": "mean: 2.797529598854292 msec\nrounds: 349"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 307.42261854668686,
            "unit": "iter/sec",
            "range": "stddev: 0.000029298773343245568",
            "extra": "mean: 3.252851090552189 msec\nrounds: 254"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 106.91665439293755,
            "unit": "iter/sec",
            "range": "stddev: 0.00006435297329308347",
            "extra": "mean: 9.353079795452857 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 48.95411672715541,
            "unit": "iter/sec",
            "range": "stddev: 0.0011827622037577279",
            "extra": "mean: 20.427291244441726 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 901.981066580024,
            "unit": "iter/sec",
            "range": "stddev: 0.000042584219773482884",
            "extra": "mean: 1.1086707216500977 msec\nrounds: 194"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 19.64818778114723,
            "unit": "iter/sec",
            "range": "stddev: 0.0005738222397228895",
            "extra": "mean: 50.89527905263187 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.646665784318541,
            "unit": "iter/sec",
            "range": "stddev: 0.0014685863578277432",
            "extra": "mean: 103.66275999999743 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 102.23089761192868,
            "unit": "iter/sec",
            "range": "stddev: 0.0007775673955974176",
            "extra": "mean: 9.781778536231068 msec\nrounds: 69"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.1841117583699063,
            "unit": "iter/sec",
            "range": "stddev: 0.06552777449488115",
            "extra": "mean: 844.5148804000041 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 56.102694042298694,
            "unit": "iter/sec",
            "range": "stddev: 0.0009886362288292238",
            "extra": "mean: 17.824455974361033 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 282.55121642226885,
            "unit": "iter/sec",
            "range": "stddev: 0.00002973438300241764",
            "extra": "mean: 3.5391813656378464 msec\nrounds: 227"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 389.84852002331553,
            "unit": "iter/sec",
            "range": "stddev: 0.00011000727722458776",
            "extra": "mean: 2.5650988746608383 msec\nrounds: 367"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797981361129,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4435.949043790211,
            "unit": "iter/sec",
            "range": "stddev: 0.00005775808731366207",
            "extra": "mean: 225.4309033147886 usec\nrounds: 362"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 28.440775710780578,
            "unit": "iter/sec",
            "range": "stddev: 0.0027704098882764304",
            "extra": "mean: 35.16078500000077 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 32.952047234671014,
            "unit": "iter/sec",
            "range": "stddev: 0.00038839950779525045",
            "extra": "mean: 30.347128142855848 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0728641542990838,
            "unit": "iter/sec",
            "range": "stddev: 0.04219209559466198",
            "extra": "mean: 325.4292899999996 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.615832196058689,
            "unit": "iter/sec",
            "range": "stddev: 0.002320904022845658",
            "extra": "mean: 178.06799866666623 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 125.34937241007671,
            "unit": "iter/sec",
            "range": "stddev: 0.0003635546376992872",
            "extra": "mean: 7.977702486842375 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.175994475949606,
            "unit": "iter/sec",
            "range": "stddev: 0.06715861216355043",
            "extra": "mean: 314.8620086000008 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.593952451609415,
            "unit": "iter/sec",
            "range": "stddev: 0.06741612786321155",
            "extra": "mean: 278.2451948000002 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.025587977836339,
            "unit": "iter/sec",
            "range": "stddev: 0.003596274261895129",
            "extra": "mean: 330.5142693999997 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 92.76092790982041,
            "unit": "iter/sec",
            "range": "stddev: 0.0007961818984275075",
            "extra": "mean: 10.780401000000476 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 30.181588735892756,
            "unit": "iter/sec",
            "range": "stddev: 0.0006666220410198269",
            "extra": "mean: 33.132782000000326 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.337101735150119,
            "unit": "iter/sec",
            "range": "stddev: 0.0023860113011115293",
            "extra": "mean: 187.36761066666693 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 9.067092534221047,
            "unit": "iter/sec",
            "range": "stddev: 0.003924429870027042",
            "extra": "mean: 110.28893729999965 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 97.22173703624277,
            "unit": "iter/sec",
            "range": "stddev: 0.0006378417063778503",
            "extra": "mean: 10.285765616666726 msec\nrounds: 60"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 36.23384366125595,
            "unit": "iter/sec",
            "range": "stddev: 0.0010131418934194321",
            "extra": "mean: 27.598507333332616 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 92.70105350282704,
            "unit": "iter/sec",
            "range": "stddev: 0.0003615197317248931",
            "extra": "mean: 10.787363921052997 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 79.27148412972487,
            "unit": "iter/sec",
            "range": "stddev: 0.00022082241468824926",
            "extra": "mean: 12.614876723684606 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 344.8500997289798,
            "unit": "iter/sec",
            "range": "stddev: 0.00007325573995052359",
            "extra": "mean: 2.899810673640249 msec\nrounds: 239"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 211.52810121362208,
            "unit": "iter/sec",
            "range": "stddev: 0.00040844258038605987",
            "extra": "mean: 4.727504261904666 msec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 841.8096477460971,
            "unit": "iter/sec",
            "range": "stddev: 0.000022839214677418013",
            "extra": "mean: 1.1879170103092185 msec\nrounds: 388"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 514.8676335988405,
            "unit": "iter/sec",
            "range": "stddev: 0.0003487172478910172",
            "extra": "mean: 1.9422467732340518 msec\nrounds: 269"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4126.88669611471,
            "unit": "iter/sec",
            "range": "stddev: 0.000021731275449991347",
            "extra": "mean: 242.31341290311119 usec\nrounds: 930"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.80103186897396,
            "unit": "iter/sec",
            "range": "stddev: 0.0010135067745552931",
            "extra": "mean: 59.52015375000119 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.466808006857327,
            "unit": "iter/sec",
            "range": "stddev: 0.0032954348427131496",
            "extra": "mean: 182.92209983332933 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.772056169582783,
            "unit": "iter/sec",
            "range": "stddev: 0.007761038161644884",
            "extra": "mean: 265.10739900000146 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 23.472074038172,
            "unit": "iter/sec",
            "range": "stddev: 0.0016372450605310876",
            "extra": "mean: 42.603819260868335 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 325.38084383898087,
            "unit": "iter/sec",
            "range": "stddev: 0.00008368475907883396",
            "extra": "mean: 3.0733216749996 msec\nrounds: 240"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 333.62442307513965,
            "unit": "iter/sec",
            "range": "stddev: 0.000048372865680530234",
            "extra": "mean: 2.9973824781250435 msec\nrounds: 320"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 288.29137124366883,
            "unit": "iter/sec",
            "range": "stddev: 0.00006789433807966086",
            "extra": "mean: 3.468712905579067 msec\nrounds: 233"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 92.39555596825775,
            "unit": "iter/sec",
            "range": "stddev: 0.00025426507198090804",
            "extra": "mean: 10.823031362499158 msec\nrounds: 80"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 40.1480573720633,
            "unit": "iter/sec",
            "range": "stddev: 0.0003516902000266199",
            "extra": "mean: 24.907805394734787 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 794.3431626407676,
            "unit": "iter/sec",
            "range": "stddev: 0.00004770006071821212",
            "extra": "mean: 1.2589017530855722 msec\nrounds: 162"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 16.10378207780075,
            "unit": "iter/sec",
            "range": "stddev: 0.0016884493200477531",
            "extra": "mean: 62.09721388235323 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.064424726024765,
            "unit": "iter/sec",
            "range": "stddev: 0.00183030900838025",
            "extra": "mean: 124.0014054285723 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 69.94545899082651,
            "unit": "iter/sec",
            "range": "stddev: 0.0010704164439591165",
            "extra": "mean: 14.296853783333557 msec\nrounds: 60"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0456931315979818,
            "unit": "iter/sec",
            "range": "stddev: 0.0321602559722876",
            "extra": "mean: 956.3034983999984 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 43.36983907178365,
            "unit": "iter/sec",
            "range": "stddev: 0.007219990819429698",
            "extra": "mean: 23.057498515151245 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 255.767949610625,
            "unit": "iter/sec",
            "range": "stddev: 0.00011416042407417663",
            "extra": "mean: 3.909794020409422 msec\nrounds: 196"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 357.33413964821807,
            "unit": "iter/sec",
            "range": "stddev: 0.00011012134996219578",
            "extra": "mean: 2.798501147929672 msec\nrounds: 338"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797983988197,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4648.242967272757,
            "unit": "iter/sec",
            "range": "stddev: 0.00005288838677525863",
            "extra": "mean: 215.13505361935194 usec\nrounds: 373"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 30.837203176194862,
            "unit": "iter/sec",
            "range": "stddev: 0.0026547658957201885",
            "extra": "mean: 32.42836239999747 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 36.9760466043934,
            "unit": "iter/sec",
            "range": "stddev: 0.0004755075533943328",
            "extra": "mean: 27.044535363636804 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.762457753468884,
            "unit": "iter/sec",
            "range": "stddev: 0.003964911852789995",
            "extra": "mean: 265.7837151999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.175144267138713,
            "unit": "iter/sec",
            "range": "stddev: 0.0009831815166799626",
            "extra": "mean: 161.93953642857244 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 112.20325699176603,
            "unit": "iter/sec",
            "range": "stddev: 0.014053244950971242",
            "extra": "mean: 8.912397258427038 msec\nrounds: 89"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.644393988279396,
            "unit": "iter/sec",
            "range": "stddev: 0.06020744635924265",
            "extra": "mean: 274.3940428000002 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.565263301775479,
            "unit": "iter/sec",
            "range": "stddev: 0.000772291269017993",
            "extra": "mean: 219.0454162000009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.2643065955000536,
            "unit": "iter/sec",
            "range": "stddev: 0.00018925674395508014",
            "extra": "mean: 306.34377340000185 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 101.82681031348807,
            "unit": "iter/sec",
            "range": "stddev: 0.000618493030624559",
            "extra": "mean: 9.820596333336576 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 31.955552297982997,
            "unit": "iter/sec",
            "range": "stddev: 0.0007090119372684962",
            "extra": "mean: 31.29346633333322 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.797973654977848,
            "unit": "iter/sec",
            "range": "stddev: 0.0026618644432218853",
            "extra": "mean: 172.47405033333507 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.76221998097288,
            "unit": "iter/sec",
            "range": "stddev: 0.0064648497030720346",
            "extra": "mean: 92.9176324000025 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 110.20510557436056,
            "unit": "iter/sec",
            "range": "stddev: 0.0008120292876709011",
            "extra": "mean: 9.073989764705166 msec\nrounds: 68"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 42.67522806199586,
            "unit": "iter/sec",
            "range": "stddev: 0.00114791634598341",
            "extra": "mean: 23.432798028572066 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 104.63186294188115,
            "unit": "iter/sec",
            "range": "stddev: 0.00028170098747364616",
            "extra": "mean: 9.557318123595488 msec\nrounds: 89"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 86.59791847414893,
            "unit": "iter/sec",
            "range": "stddev: 0.0003679139144509045",
            "extra": "mean: 11.547621670589212 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 373.0767865453957,
            "unit": "iter/sec",
            "range": "stddev: 0.00004056733119724143",
            "extra": "mean: 2.680413352060222 msec\nrounds: 267"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 228.2475089453056,
            "unit": "iter/sec",
            "range": "stddev: 0.0004159694214391015",
            "extra": "mean: 4.381208822917 msec\nrounds: 96"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 844.8376457752612,
            "unit": "iter/sec",
            "range": "stddev: 0.000010242263904644192",
            "extra": "mean: 1.1836593752665399 msec\nrounds: 469"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 544.2244089094146,
            "unit": "iter/sec",
            "range": "stddev: 0.000323006901338953",
            "extra": "mean: 1.8374773046360156 msec\nrounds: 302"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4426.014389151481,
            "unit": "iter/sec",
            "range": "stddev: 0.000015451648265062523",
            "extra": "mean: 225.93690667863189 usec\nrounds: 1093"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 18.74592854053636,
            "unit": "iter/sec",
            "range": "stddev: 0.0006900828301143438",
            "extra": "mean: 53.3449168888909 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.809447203755386,
            "unit": "iter/sec",
            "range": "stddev: 0.0010143551904679448",
            "extra": "mean: 172.13341733333465 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.1502036560961715,
            "unit": "iter/sec",
            "range": "stddev: 0.0042144036965630315",
            "extra": "mean: 240.9520310000005 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.404436568948938,
            "unit": "iter/sec",
            "range": "stddev: 0.00012081417745824695",
            "extra": "mean: 37.87242334782402 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 349.4007951712474,
            "unit": "iter/sec",
            "range": "stddev: 0.00004115813923442922",
            "extra": "mean: 2.8620427137547946 msec\nrounds: 269"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 357.8042988490408,
            "unit": "iter/sec",
            "range": "stddev: 0.00004406530206720285",
            "extra": "mean: 2.7948238833818606 msec\nrounds: 343"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 308.9240744603756,
            "unit": "iter/sec",
            "range": "stddev: 0.00005332071216584286",
            "extra": "mean: 3.2370413401635543 msec\nrounds: 244"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 99.65104255190106,
            "unit": "iter/sec",
            "range": "stddev: 0.00020417693177128454",
            "extra": "mean: 10.035017942528519 msec\nrounds: 87"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 45.23940371244967,
            "unit": "iter/sec",
            "range": "stddev: 0.0011582465567566505",
            "extra": "mean: 22.104623799999484 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 887.3257467046159,
            "unit": "iter/sec",
            "range": "stddev: 0.000029681517863028534",
            "extra": "mean: 1.126981836956538 msec\nrounds: 184"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 18.761787239409575,
            "unit": "iter/sec",
            "range": "stddev: 0.0012749361150268346",
            "extra": "mean: 53.29982625000014 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.276107410203098,
            "unit": "iter/sec",
            "range": "stddev: 0.0008275951613298917",
            "extra": "mean: 107.80384010000432 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 82.78243025141178,
            "unit": "iter/sec",
            "range": "stddev: 0.0004340725516175704",
            "extra": "mean: 12.07985797183027 msec\nrounds: 71"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.1817009624111097,
            "unit": "iter/sec",
            "range": "stddev: 0.06573996264651157",
            "extra": "mean: 846.2377807999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 49.90137164609492,
            "unit": "iter/sec",
            "range": "stddev: 0.006142738699059333",
            "extra": "mean: 20.03952931578898 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 282.8023439536191,
            "unit": "iter/sec",
            "range": "stddev: 0.0000429234181632954",
            "extra": "mean: 3.5360385844751154 msec\nrounds: 219"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 393.98977723334093,
            "unit": "iter/sec",
            "range": "stddev: 0.000017372357597533245",
            "extra": "mean: 2.5381369207652025 msec\nrounds: 366"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797985789755,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2864.8424199102906,
            "unit": "iter/sec",
            "range": "stddev: 0.000022550638825147376",
            "extra": "mean: 349.05933849978175 usec\nrounds: 387"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 30.17302898474787,
            "unit": "iter/sec",
            "range": "stddev: 0.001837454695676328",
            "extra": "mean: 33.142181400000936 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 37.30081032427458,
            "unit": "iter/sec",
            "range": "stddev: 0.0008680116483682018",
            "extra": "mean: 26.80906906060486 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.074213973627451,
            "unit": "iter/sec",
            "range": "stddev: 0.00184271595115782",
            "extra": "mean: 325.2864011999918 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.845302482005629,
            "unit": "iter/sec",
            "range": "stddev: 0.002067175796735457",
            "extra": "mean: 206.38546379999525 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 111.01086358065089,
            "unit": "iter/sec",
            "range": "stddev: 0.00021822009670466005",
            "extra": "mean: 9.008127382717698 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.1739395192260593,
            "unit": "iter/sec",
            "range": "stddev: 0.06329740627518785",
            "extra": "mean: 459.9943977999942 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.8428911885665613,
            "unit": "iter/sec",
            "range": "stddev: 0.003985917256045828",
            "extra": "mean: 351.7545814000073 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.63376311643926,
            "unit": "iter/sec",
            "range": "stddev: 0.004376382025155201",
            "extra": "mean: 612.0838388000038 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 78.56565306053648,
            "unit": "iter/sec",
            "range": "stddev: 0.00046418830907020854",
            "extra": "mean: 12.728208333347387 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 26.70722794267785,
            "unit": "iter/sec",
            "range": "stddev: 0.001243300329665383",
            "extra": "mean: 37.44304733334047 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.865039143715757,
            "unit": "iter/sec",
            "range": "stddev: 0.0017211043463718479",
            "extra": "mean: 205.5481919999996 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 9.02558943962932,
            "unit": "iter/sec",
            "range": "stddev: 0.0035434649862890553",
            "extra": "mean: 110.79608780000854 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 102.10304019524376,
            "unit": "iter/sec",
            "range": "stddev: 0.0012235837781560711",
            "extra": "mean: 9.794027661544428 msec\nrounds: 65"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 45.41939964780806,
            "unit": "iter/sec",
            "range": "stddev: 0.0007029329945438907",
            "extra": "mean: 22.01702373334342 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 73.86374560772977,
            "unit": "iter/sec",
            "range": "stddev: 0.0006638514961882222",
            "extra": "mean: 13.538441515147738 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 60.97946016646875,
            "unit": "iter/sec",
            "range": "stddev: 0.00027873999921898237",
            "extra": "mean: 16.398964459017595 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 373.1183828017806,
            "unit": "iter/sec",
            "range": "stddev: 0.000048628444156107194",
            "extra": "mean: 2.680114532258923 msec\nrounds: 310"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 224.26413470970118,
            "unit": "iter/sec",
            "range": "stddev: 0.00011892098684949655",
            "extra": "mean: 4.459027749998681 msec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 1079.458223542586,
            "unit": "iter/sec",
            "range": "stddev: 0.00004504110408663484",
            "extra": "mean: 926.3906450387507 usec\nrounds: 524"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 451.85263456903743,
            "unit": "iter/sec",
            "range": "stddev: 0.0006882714065461704",
            "extra": "mean: 2.2131109204525674 msec\nrounds: 264"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 5964.309044675887,
            "unit": "iter/sec",
            "range": "stddev: 0.00003497312000797885",
            "extra": "mean: 167.6640148103429 usec\nrounds: 1283"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.863444874572338,
            "unit": "iter/sec",
            "range": "stddev: 0.0007908843235274794",
            "extra": "mean: 59.29986473332368 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.165013975537764,
            "unit": "iter/sec",
            "range": "stddev: 0.00020123176201606614",
            "extra": "mean: 193.61031833333678 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.382136244822382,
            "unit": "iter/sec",
            "range": "stddev: 0.0031662449310648393",
            "extra": "mean: 295.67111660001046 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 21.24661470479176,
            "unit": "iter/sec",
            "range": "stddev: 0.0002594082769926977",
            "extra": "mean: 47.066321571429896 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 272.38343646551436,
            "unit": "iter/sec",
            "range": "stddev: 0.00006051530392807956",
            "extra": "mean: 3.671295189517175 msec\nrounds: 248"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 279.1397411771807,
            "unit": "iter/sec",
            "range": "stddev: 0.00005304700343649048",
            "extra": "mean: 3.582435076362923 msec\nrounds: 275"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 249.37079179312883,
            "unit": "iter/sec",
            "range": "stddev: 0.000020151330903764138",
            "extra": "mean: 4.010092733031752 msec\nrounds: 221"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 82.72176414212196,
            "unit": "iter/sec",
            "range": "stddev: 0.0000475011827251459",
            "extra": "mean: 12.088717042856192 msec\nrounds: 70"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 48.35112177191409,
            "unit": "iter/sec",
            "range": "stddev: 0.0010533172317180922",
            "extra": "mean: 20.682043422224677 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 604.3618712524363,
            "unit": "iter/sec",
            "range": "stddev: 0.000027700299761034736",
            "extra": "mean: 1.6546378048761936 msec\nrounds: 164"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.975610735334387,
            "unit": "iter/sec",
            "range": "stddev: 0.0017342622486117005",
            "extra": "mean: 66.77523993332292 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.833426482697867,
            "unit": "iter/sec",
            "range": "stddev: 0.004186058825704437",
            "extra": "mean: 146.33946857143852 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 86.53590418974663,
            "unit": "iter/sec",
            "range": "stddev: 0.0007814357903401686",
            "extra": "mean: 11.555897050631232 msec\nrounds: 79"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8369726868458301,
            "unit": "iter/sec",
            "range": "stddev: 0.05700972428452429",
            "extra": "mean: 1.1947821186000056 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 36.5537233485498,
            "unit": "iter/sec",
            "range": "stddev: 0.014666886984324867",
            "extra": "mean: 27.356994264708003 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 240.59428523716804,
            "unit": "iter/sec",
            "range": "stddev: 0.00003683293453863014",
            "extra": "mean: 4.156374699483161 msec\nrounds: 193"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 270.7512375484491,
            "unit": "iter/sec",
            "range": "stddev: 0.0001778529840039215",
            "extra": "mean: 3.6934272546808087 msec\nrounds: 267"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797988984048,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7923.2644794421785,
            "unit": "iter/sec",
            "range": "stddev: 0.000011184650816417642",
            "extra": "mean: 126.2106045550562 usec\nrounds: 483"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 43.79637258471229,
            "unit": "iter/sec",
            "range": "stddev: 0.0010683737514599408",
            "extra": "mean: 22.832941199999368 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 66.85411585270354,
            "unit": "iter/sec",
            "range": "stddev: 0.0010075764767177057",
            "extra": "mean: 14.957942188679182 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 4.597692042824224,
            "unit": "iter/sec",
            "range": "stddev: 0.0017900875396308095",
            "extra": "mean: 217.50043079999983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 7.914011124630495,
            "unit": "iter/sec",
            "range": "stddev: 0.01127980186502265",
            "extra": "mean: 126.35817466666627 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 167.41260719772504,
            "unit": "iter/sec",
            "range": "stddev: 0.012367846410104159",
            "extra": "mean: 5.9732657936503895 msec\nrounds: 126"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 4.032430659594278,
            "unit": "iter/sec",
            "range": "stddev: 0.07497145381883918",
            "extra": "mean: 247.98938516666644 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 5.223130752930294,
            "unit": "iter/sec",
            "range": "stddev: 0.059681518597581695",
            "extra": "mean: 191.45605333333413 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 4.736864424371145,
            "unit": "iter/sec",
            "range": "stddev: 0.0030320662229918575",
            "extra": "mean: 211.1101163999976 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 109.59435767333088,
            "unit": "iter/sec",
            "range": "stddev: 0.0004080530331759581",
            "extra": "mean: 9.124557333331987 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 38.101860803442236,
            "unit": "iter/sec",
            "range": "stddev: 0.0010497971914158477",
            "extra": "mean: 26.245437333329846 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 7.784944095615842,
            "unit": "iter/sec",
            "range": "stddev: 0.0007647165807979114",
            "extra": "mean: 128.4530739999994 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 13.655372523200725,
            "unit": "iter/sec",
            "range": "stddev: 0.011479789599166493",
            "extra": "mean: 73.23125006666658 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 185.84633670228934,
            "unit": "iter/sec",
            "range": "stddev: 0.0013050396831207108",
            "extra": "mean: 5.380789407767118 msec\nrounds: 103"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 77.31875906376219,
            "unit": "iter/sec",
            "range": "stddev: 0.0006688525283229694",
            "extra": "mean: 12.933471929824085 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 150.00057173295656,
            "unit": "iter/sec",
            "range": "stddev: 0.00008068776780794943",
            "extra": "mean: 6.6666412564098945 msec\nrounds: 117"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 124.38027310488954,
            "unit": "iter/sec",
            "range": "stddev: 0.00010541321814683914",
            "extra": "mean: 8.039860140495936 msec\nrounds: 121"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 699.6093608913104,
            "unit": "iter/sec",
            "range": "stddev: 0.000025823142209250584",
            "extra": "mean: 1.429369096385429 msec\nrounds: 498"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 317.7318418567221,
            "unit": "iter/sec",
            "range": "stddev: 0.0000658465902087291",
            "extra": "mean: 3.147308101562385 msec\nrounds: 128"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 1267.1915363636128,
            "unit": "iter/sec",
            "range": "stddev: 0.00046417733028801593",
            "extra": "mean: 789.1466848568472 usec\nrounds: 733"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 1040.0032438831379,
            "unit": "iter/sec",
            "range": "stddev: 0.00003442568807010804",
            "extra": "mean: 961.5354623955068 usec\nrounds: 359"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 9885.96734811882,
            "unit": "iter/sec",
            "range": "stddev: 0.000004164640180659327",
            "extra": "mean: 101.15347995664662 usec\nrounds: 1846"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 23.076627848240193,
            "unit": "iter/sec",
            "range": "stddev: 0.0008800099048123824",
            "extra": "mean: 43.333887714285744 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 7.2892448672611,
            "unit": "iter/sec",
            "range": "stddev: 0.0013866358113811918",
            "extra": "mean: 137.1884218750008 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 5.3737880841671855,
            "unit": "iter/sec",
            "range": "stddev: 0.0032618875951726575",
            "extra": "mean: 186.08846949999838 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 32.483358467425646,
            "unit": "iter/sec",
            "range": "stddev: 0.0006300983255047677",
            "extra": "mean: 30.7849941379307 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 442.2295902700296,
            "unit": "iter/sec",
            "range": "stddev: 0.00006240413419471786",
            "extra": "mean: 2.261268856725283 msec\nrounds: 342"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 459.050144669084,
            "unit": "iter/sec",
            "range": "stddev: 0.0000622200165608195",
            "extra": "mean: 2.178411251173597 msec\nrounds: 426"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 399.9717250367973,
            "unit": "iter/sec",
            "range": "stddev: 0.000038543107120681195",
            "extra": "mean: 2.5001767310126737 msec\nrounds: 316"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 130.0439346562995,
            "unit": "iter/sec",
            "range": "stddev: 0.00012673438023650012",
            "extra": "mean: 7.689708886792426 msec\nrounds: 106"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 66.02460851531143,
            "unit": "iter/sec",
            "range": "stddev: 0.002116182870876249",
            "extra": "mean: 15.145867919354572 msec\nrounds: 62"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1033.7488272194234,
            "unit": "iter/sec",
            "range": "stddev: 0.000030158700565821085",
            "extra": "mean: 967.3529716979693 usec\nrounds: 212"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 25.12043908166178,
            "unit": "iter/sec",
            "range": "stddev: 0.0010641246635279334",
            "extra": "mean: 39.80822137500025 msec\nrounds: 24"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 11.679182878739644,
            "unit": "iter/sec",
            "range": "stddev: 0.009177048752286051",
            "extra": "mean: 85.6224284166629 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 128.32967407792603,
            "unit": "iter/sec",
            "range": "stddev: 0.0005548796251218858",
            "extra": "mean: 7.792429983051051 msec\nrounds: 118"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.2922502695566196,
            "unit": "iter/sec",
            "range": "stddev: 0.09952375388629822",
            "extra": "mean: 773.8439090000014 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 62.634181664084686,
            "unit": "iter/sec",
            "range": "stddev: 0.010520267716325178",
            "extra": "mean: 15.96572308333381 msec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 342.00122798055804,
            "unit": "iter/sec",
            "range": "stddev: 0.00009997369980023578",
            "extra": "mean: 2.923966109434109 msec\nrounds: 265"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 435.29510386737775,
            "unit": "iter/sec",
            "range": "stddev: 0.00003155401812919796",
            "extra": "mean: 2.2972920924575164 msec\nrounds: 411"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797991668976,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7727.23628635496,
            "unit": "iter/sec",
            "range": "stddev: 0.000021411658118184283",
            "extra": "mean: 129.41237499956318 usec\nrounds: 440"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 41.520587206737865,
            "unit": "iter/sec",
            "range": "stddev: 0.0023681296005210566",
            "extra": "mean: 24.084437799996294 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 60.55872841776116,
            "unit": "iter/sec",
            "range": "stddev: 0.0010808094518580265",
            "extra": "mean: 16.512896259999934 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 4.301234013026979,
            "unit": "iter/sec",
            "range": "stddev: 0.002786071970298836",
            "extra": "mean: 232.4914192000108 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 7.934796641749822,
            "unit": "iter/sec",
            "range": "stddev: 0.0030680152730826306",
            "extra": "mean: 126.02717437500388 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 149.4200193137985,
            "unit": "iter/sec",
            "range": "stddev: 0.01591546614946353",
            "extra": "mean: 6.692543640353103 msec\nrounds: 114"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 4.009964759218726,
            "unit": "iter/sec",
            "range": "stddev: 0.07780969589002773",
            "extra": "mean: 249.3787501999975 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 5.042097412488317,
            "unit": "iter/sec",
            "range": "stddev: 0.005320577830928046",
            "extra": "mean: 198.33016266666922 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 4.4677416121491484,
            "unit": "iter/sec",
            "range": "stddev: 0.0035616804037281844",
            "extra": "mean: 223.82673099999693 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 104.94845981143082,
            "unit": "iter/sec",
            "range": "stddev: 0.00012301833339400592",
            "extra": "mean: 9.528486666662653 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 32.967570229752724,
            "unit": "iter/sec",
            "range": "stddev: 0.0008497527207653409",
            "extra": "mean: 30.332838999991434 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 6.1984155333353375,
            "unit": "iter/sec",
            "range": "stddev: 0.003270628743273905",
            "extra": "mean: 161.3315523333275 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 12.401701265761341,
            "unit": "iter/sec",
            "range": "stddev: 0.0024413462767460432",
            "extra": "mean: 80.63409838461465 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 161.16867213607512,
            "unit": "iter/sec",
            "range": "stddev: 0.0003561077682193406",
            "extra": "mean: 6.204679772727156 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 69.67685492736553,
            "unit": "iter/sec",
            "range": "stddev: 0.0005457726622284861",
            "extra": "mean: 14.351968111110178 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 121.74721193399742,
            "unit": "iter/sec",
            "range": "stddev: 0.0006641142063147529",
            "extra": "mean: 8.213740455445732 msec\nrounds: 101"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 98.72846138640521,
            "unit": "iter/sec",
            "range": "stddev: 0.00045658179231659527",
            "extra": "mean: 10.128791494948779 msec\nrounds: 99"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 510.942290564476,
            "unit": "iter/sec",
            "range": "stddev: 0.00011270571599600746",
            "extra": "mean: 1.9571681938780707 msec\nrounds: 294"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 266.8766851831771,
            "unit": "iter/sec",
            "range": "stddev: 0.0003543469803309147",
            "extra": "mean: 3.7470489387771977 msec\nrounds: 49"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 1052.4663673709686,
            "unit": "iter/sec",
            "range": "stddev: 0.000026937943896484102",
            "extra": "mean: 950.1491268533092 usec\nrounds: 607"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 906.7759565754004,
            "unit": "iter/sec",
            "range": "stddev: 0.0006404684794725228",
            "extra": "mean: 1.1028082435893831 msec\nrounds: 312"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 9206.62421550918,
            "unit": "iter/sec",
            "range": "stddev: 0.000004705785847548828",
            "extra": "mean: 108.61744506910931 usec\nrounds: 1602"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 22.216412580962952,
            "unit": "iter/sec",
            "range": "stddev: 0.0009493437807709769",
            "extra": "mean: 45.011767599999075 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 7.125445049062874,
            "unit": "iter/sec",
            "range": "stddev: 0.001349985879361668",
            "extra": "mean: 140.3421110000025 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.843035284376252,
            "unit": "iter/sec",
            "range": "stddev: 0.006246387801005807",
            "extra": "mean: 206.48208019999856 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 31.71012974476362,
            "unit": "iter/sec",
            "range": "stddev: 0.0011519481872343765",
            "extra": "mean: 31.535664093746973 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 405.66119322677304,
            "unit": "iter/sec",
            "range": "stddev: 0.00012040899323394915",
            "extra": "mean: 2.4651113212127718 msec\nrounds: 330"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 422.8255879241723,
            "unit": "iter/sec",
            "range": "stddev: 0.00009618391296517022",
            "extra": "mean: 2.365041351705838 msec\nrounds: 381"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 344.624870748298,
            "unit": "iter/sec",
            "range": "stddev: 0.00019758035280444269",
            "extra": "mean: 2.901705839827112 msec\nrounds: 231"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 109.81645958487672,
            "unit": "iter/sec",
            "range": "stddev: 0.0013685311969000764",
            "extra": "mean: 9.10610307216382 msec\nrounds: 97"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 72.20957336960078,
            "unit": "iter/sec",
            "range": "stddev: 0.0014565605340592894",
            "extra": "mean: 13.848579258065332 msec\nrounds: 62"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1050.982465449395,
            "unit": "iter/sec",
            "range": "stddev: 0.000056847857456123905",
            "extra": "mean: 951.4906602865203 usec\nrounds: 209"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 23.346536195145045,
            "unit": "iter/sec",
            "range": "stddev: 0.0015127564594036931",
            "extra": "mean: 42.832906416668 msec\nrounds: 24"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 11.337998764871651,
            "unit": "iter/sec",
            "range": "stddev: 0.0006403616421614044",
            "extra": "mean: 88.19898650000606 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 114.9719495762163,
            "unit": "iter/sec",
            "range": "stddev: 0.000318800841131403",
            "extra": "mean: 8.697773706421216 msec\nrounds: 109"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.221793101659765,
            "unit": "iter/sec",
            "range": "stddev: 0.04305237182771663",
            "extra": "mean: 818.4691816000054 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 57.62685599042745,
            "unit": "iter/sec",
            "range": "stddev: 0.0010927403048184602",
            "extra": "mean: 17.35302026829492 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 302.3604795078647,
            "unit": "iter/sec",
            "range": "stddev: 0.0006736635130761374",
            "extra": "mean: 3.3073105375002854 msec\nrounds: 240"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 419.0803184362512,
            "unit": "iter/sec",
            "range": "stddev: 0.0000686201567688514",
            "extra": "mean: 2.3861774366579227 msec\nrounds: 371"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797992173815,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2834.0379856336112,
            "unit": "iter/sec",
            "range": "stddev: 0.000023753892861284054",
            "extra": "mean: 352.8534215381831 usec\nrounds: 325"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 29.56595044176463,
            "unit": "iter/sec",
            "range": "stddev: 0.001924451282476138",
            "extra": "mean: 33.82269080000242 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 36.45765236325114,
            "unit": "iter/sec",
            "range": "stddev: 0.0003933979296716319",
            "extra": "mean: 27.429083749999972 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.9874596916179526,
            "unit": "iter/sec",
            "range": "stddev: 0.0013672182318047725",
            "extra": "mean: 334.73254980000036 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.811407338715593,
            "unit": "iter/sec",
            "range": "stddev: 0.0007983565385266146",
            "extra": "mean: 207.83939699999507 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 110.6292593739522,
            "unit": "iter/sec",
            "range": "stddev: 0.00019911530157620214",
            "extra": "mean: 9.039199987950486 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.077481869334766,
            "unit": "iter/sec",
            "range": "stddev: 0.06131999734193826",
            "extra": "mean: 481.3519746000054 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.6364576150524313,
            "unit": "iter/sec",
            "range": "stddev: 0.05659542776443948",
            "extra": "mean: 379.29682399999933 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.58638488547865,
            "unit": "iter/sec",
            "range": "stddev: 0.003868488846080551",
            "extra": "mean: 630.3640492 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 77.21014225223448,
            "unit": "iter/sec",
            "range": "stddev: 0.00047713653270311124",
            "extra": "mean: 12.951666333331483 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 24.653805915668855,
            "unit": "iter/sec",
            "range": "stddev: 0.0011556470214058802",
            "extra": "mean: 40.56168866667539 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.674430547821232,
            "unit": "iter/sec",
            "range": "stddev: 0.0023696023435936043",
            "extra": "mean: 213.92980166666575 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 9.107848622164175,
            "unit": "iter/sec",
            "range": "stddev: 0.003734006154405751",
            "extra": "mean: 109.79541288888741 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 102.48672086936267,
            "unit": "iter/sec",
            "range": "stddev: 0.0002445147650529718",
            "extra": "mean: 9.757361651512644 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 44.19414435592763,
            "unit": "iter/sec",
            "range": "stddev: 0.002039481174205107",
            "extra": "mean: 22.627432085714158 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 72.72954325145433,
            "unit": "iter/sec",
            "range": "stddev: 0.0003507139819624313",
            "extra": "mean: 13.749570742423213 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 59.99694774872193,
            "unit": "iter/sec",
            "range": "stddev: 0.00031907545103537977",
            "extra": "mean: 16.667514557376833 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 357.03635578988747,
            "unit": "iter/sec",
            "range": "stddev: 0.0001391275684568954",
            "extra": "mean: 2.800835219672953 msec\nrounds: 305"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 226.4170307203796,
            "unit": "iter/sec",
            "range": "stddev: 0.00018202694071577026",
            "extra": "mean: 4.416628894117861 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 959.0951396562123,
            "unit": "iter/sec",
            "range": "stddev: 0.0006127215183565478",
            "extra": "mean: 1.04264942929275 msec\nrounds: 396"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 460.64487379609403,
            "unit": "iter/sec",
            "range": "stddev: 0.00005323133340414981",
            "extra": "mean: 2.1708697022050294 msec\nrounds: 272"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6220.210054126772,
            "unit": "iter/sec",
            "range": "stddev: 0.000013537971637910388",
            "extra": "mean: 160.7662749807869 usec\nrounds: 1291"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.756373906523066,
            "unit": "iter/sec",
            "range": "stddev: 0.0001856814541350364",
            "extra": "mean: 59.67878286666253 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.102071242198778,
            "unit": "iter/sec",
            "range": "stddev: 0.002210471042240915",
            "extra": "mean: 195.99883116666206 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.3488781155838265,
            "unit": "iter/sec",
            "range": "stddev: 0.008622810700654054",
            "extra": "mean: 298.60746359998984 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 21.198384958443828,
            "unit": "iter/sec",
            "range": "stddev: 0.00013443204044544057",
            "extra": "mean: 47.173405047617834 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 270.27150386923597,
            "unit": "iter/sec",
            "range": "stddev: 0.00005902116956595843",
            "extra": "mean: 3.6999831121072413 msec\nrounds: 223"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 271.36956110902025,
            "unit": "iter/sec",
            "range": "stddev: 0.000035198083780585325",
            "extra": "mean: 3.6850116715863317 msec\nrounds: 271"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 244.14051281961088,
            "unit": "iter/sec",
            "range": "stddev: 0.00008711915693984586",
            "extra": "mean: 4.096001882075484 msec\nrounds: 212"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 80.12043145896077,
            "unit": "iter/sec",
            "range": "stddev: 0.00017762997345342396",
            "extra": "mean: 12.481210869567263 msec\nrounds: 69"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 45.17168605993545,
            "unit": "iter/sec",
            "range": "stddev: 0.00153806834742627",
            "extra": "mean: 22.137761222221446 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 608.7924121895139,
            "unit": "iter/sec",
            "range": "stddev: 0.00002825923127489808",
            "extra": "mean: 1.6425960310568148 msec\nrounds: 161"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.773909412685395,
            "unit": "iter/sec",
            "range": "stddev: 0.000464007527102708",
            "extra": "mean: 67.68689126666534 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.984352758952248,
            "unit": "iter/sec",
            "range": "stddev: 0.0038769285620536575",
            "extra": "mean: 143.1771897142856 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 83.75096905630194,
            "unit": "iter/sec",
            "range": "stddev: 0.0005540596986000092",
            "extra": "mean: 11.940160349998408 msec\nrounds: 80"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8257100103883812,
            "unit": "iter/sec",
            "range": "stddev: 0.07739771689963933",
            "extra": "mean: 1.2110789350000004 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 39.548490938044225,
            "unit": "iter/sec",
            "range": "stddev: 0.0006318992332533166",
            "extra": "mean: 25.285414848485054 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 239.86712898202546,
            "unit": "iter/sec",
            "range": "stddev: 0.00008710501464054535",
            "extra": "mean: 4.168974732986175 msec\nrounds: 191"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 270.9408173906393,
            "unit": "iter/sec",
            "range": "stddev: 0.00009899564523028211",
            "extra": "mean: 3.6908429288386313 msec\nrounds: 267"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797992854016,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2947.504779113063,
            "unit": "iter/sec",
            "range": "stddev: 0.000022772666472022673",
            "extra": "mean: 339.2700181815859 usec\nrounds: 385"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 30.554353004118845,
            "unit": "iter/sec",
            "range": "stddev: 0.002001761626981211",
            "extra": "mean: 32.728560800001105 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 37.34976671760048,
            "unit": "iter/sec",
            "range": "stddev: 0.0007791600264776165",
            "extra": "mean: 26.773928939394583 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.924844996377005,
            "unit": "iter/sec",
            "range": "stddev: 0.0013015247536345357",
            "extra": "mean: 341.89845999999875 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.877431749682953,
            "unit": "iter/sec",
            "range": "stddev: 0.002977303901068131",
            "extra": "mean: 205.02593399999967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 111.32505676939232,
            "unit": "iter/sec",
            "range": "stddev: 0.0001741285713684807",
            "extra": "mean: 8.9827037058825 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.1657406446961556,
            "unit": "iter/sec",
            "range": "stddev: 0.04817460234806762",
            "extra": "mean: 461.7358050000007 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.6449330528722332,
            "unit": "iter/sec",
            "range": "stddev: 0.0578650152218088",
            "extra": "mean: 378.08140320000234 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.58891892517669,
            "unit": "iter/sec",
            "range": "stddev: 0.0041525794144683745",
            "extra": "mean: 629.3587319999972 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 77.92030498215053,
            "unit": "iter/sec",
            "range": "stddev: 0.00031978307965905943",
            "extra": "mean: 12.833625333333506 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 25.73591196877137,
            "unit": "iter/sec",
            "range": "stddev: 0.0008119189053400485",
            "extra": "mean: 38.85620999999636 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.691488982489944,
            "unit": "iter/sec",
            "range": "stddev: 0.0028481423506221274",
            "extra": "mean: 213.15194466667245 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 9.045249075586261,
            "unit": "iter/sec",
            "range": "stddev: 0.00317815990097123",
            "extra": "mean: 110.55527511111525 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 102.06109426277807,
            "unit": "iter/sec",
            "range": "stddev: 0.0008052830378421888",
            "extra": "mean: 9.798052893939062 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 42.65216179751155,
            "unit": "iter/sec",
            "range": "stddev: 0.0020198114101350737",
            "extra": "mean: 23.44547047222218 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 69.71258785835528,
            "unit": "iter/sec",
            "range": "stddev: 0.0003367514615581324",
            "extra": "mean: 14.344611650794524 msec\nrounds: 63"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 60.17626892870467,
            "unit": "iter/sec",
            "range": "stddev: 0.0008980276887827576",
            "extra": "mean: 16.6178465000011 msec\nrounds: 60"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 367.2881866112605,
            "unit": "iter/sec",
            "range": "stddev: 0.00009431008617982923",
            "extra": "mean: 2.7226576744174036 msec\nrounds: 301"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 233.06129324498207,
            "unit": "iter/sec",
            "range": "stddev: 0.00013162326570882027",
            "extra": "mean: 4.290716772728328 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 1056.0068625461975,
            "unit": "iter/sec",
            "range": "stddev: 0.00004899291205990117",
            "extra": "mean: 946.9635430103586 usec\nrounds: 558"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 454.1292616363583,
            "unit": "iter/sec",
            "range": "stddev: 0.0006190802559748076",
            "extra": "mean: 2.202016219780052 msec\nrounds: 273"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6292.53582417798,
            "unit": "iter/sec",
            "range": "stddev: 0.0000102614394590308",
            "extra": "mean: 158.91844368333557 usec\nrounds: 1314"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.897045985650088,
            "unit": "iter/sec",
            "range": "stddev: 0.00025147103364750955",
            "extra": "mean: 59.18194226666931 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.122766956428052,
            "unit": "iter/sec",
            "range": "stddev: 0.0006310610655085156",
            "extra": "mean: 195.20700599998975 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.339161525895466,
            "unit": "iter/sec",
            "range": "stddev: 0.007814314217127485",
            "extra": "mean: 299.47637820001205 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 21.23545912112009,
            "unit": "iter/sec",
            "range": "stddev: 0.0001486090197121182",
            "extra": "mean: 47.09104683333325 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 273.5174435176146,
            "unit": "iter/sec",
            "range": "stddev: 0.000033734671531700126",
            "extra": "mean: 3.6560739495782824 msec\nrounds: 238"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 279.86056626071394,
            "unit": "iter/sec",
            "range": "stddev: 0.000025568694765802394",
            "extra": "mean: 3.5732079490913873 msec\nrounds: 275"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 249.9025207724822,
            "unit": "iter/sec",
            "range": "stddev: 0.000045378927202514235",
            "extra": "mean: 4.001560276018289 msec\nrounds: 221"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 82.09485431176704,
            "unit": "iter/sec",
            "range": "stddev: 0.00022083161895502463",
            "extra": "mean: 12.181031422534181 msec\nrounds: 71"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 52.46369353823187,
            "unit": "iter/sec",
            "range": "stddev: 0.0003237553507672587",
            "extra": "mean: 19.060800575759497 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 608.316089220553,
            "unit": "iter/sec",
            "range": "stddev: 0.00004251919505276852",
            "extra": "mean: 1.6438822147237946 msec\nrounds: 163"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.879394089169628,
            "unit": "iter/sec",
            "range": "stddev: 0.0019224459221047871",
            "extra": "mean: 67.20703773333601 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.017070312043475,
            "unit": "iter/sec",
            "range": "stddev: 0.0019908830055892987",
            "extra": "mean: 142.50961662500217 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 87.37746867096386,
            "unit": "iter/sec",
            "range": "stddev: 0.00020322521954681307",
            "extra": "mean: 11.444597963414186 msec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8373128645143337,
            "unit": "iter/sec",
            "range": "stddev: 0.05202486874005761",
            "extra": "mean: 1.1942967108000062 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 35.74061327892601,
            "unit": "iter/sec",
            "range": "stddev: 0.014511538543208915",
            "extra": "mean: 27.979374393937356 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 238.27185162714844,
            "unit": "iter/sec",
            "range": "stddev: 0.0003007136629103714",
            "extra": "mean: 4.196886846562203 msec\nrounds: 189"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 270.2005848424224,
            "unit": "iter/sec",
            "range": "stddev: 0.00013165963521109163",
            "extra": "mean: 3.700954239544624 msec\nrounds: 263"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797993410524,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2800.989139416381,
            "unit": "iter/sec",
            "range": "stddev: 0.000021068458829793857",
            "extra": "mean: 357.0167359550568 usec\nrounds: 356"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 28.961471239958087,
            "unit": "iter/sec",
            "range": "stddev: 0.002106684391016136",
            "extra": "mean: 34.52863260000072 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 33.91286918799245,
            "unit": "iter/sec",
            "range": "stddev: 0.0010421235269918094",
            "extra": "mean: 29.48733103225812 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.864084766882514,
            "unit": "iter/sec",
            "range": "stddev: 0.0013594031265428909",
            "extra": "mean: 349.1516771999997 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.689366650754437,
            "unit": "iter/sec",
            "range": "stddev: 0.001670813140968116",
            "extra": "mean: 213.24841379999953 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 89.33252171446287,
            "unit": "iter/sec",
            "range": "stddev: 0.001084749979865524",
            "extra": "mean: 11.194131552631417 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.1118373386517786,
            "unit": "iter/sec",
            "range": "stddev: 0.06560940322918876",
            "extra": "mean: 473.5213179999988 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.476926098330891,
            "unit": "iter/sec",
            "range": "stddev: 0.061362443881236926",
            "extra": "mean: 403.7262155999983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.6118498470946174,
            "unit": "iter/sec",
            "range": "stddev: 0.005133430082906568",
            "extra": "mean: 620.4051834000012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 71.65781330402172,
            "unit": "iter/sec",
            "range": "stddev: 0.00028982071724576103",
            "extra": "mean: 13.955212333333597 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 23.02293729964527,
            "unit": "iter/sec",
            "range": "stddev: 0.00010761745534921158",
            "extra": "mean: 43.43494433333698 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.245871049977781,
            "unit": "iter/sec",
            "range": "stddev: 0.0004001741025019304",
            "extra": "mean: 235.52293233333899 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.9465709227788,
            "unit": "iter/sec",
            "range": "stddev: 0.004715585602074224",
            "extra": "mean: 111.77466860000038 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 86.26667291898092,
            "unit": "iter/sec",
            "range": "stddev: 0.0008388765334302674",
            "extra": "mean: 11.591962065572766 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 40.61010082423315,
            "unit": "iter/sec",
            "range": "stddev: 0.0018961624303374084",
            "extra": "mean: 24.624415593749838 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 61.355156301418475,
            "unit": "iter/sec",
            "range": "stddev: 0.00196954177823532",
            "extra": "mean: 16.29854865151539 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 54.24376433105389,
            "unit": "iter/sec",
            "range": "stddev: 0.0007321829430613419",
            "extra": "mean: 18.435298735849575 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 328.1756805805255,
            "unit": "iter/sec",
            "range": "stddev: 0.00019275267257177461",
            "extra": "mean: 3.0471484000004287 msec\nrounds: 240"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 195.03309363155498,
            "unit": "iter/sec",
            "range": "stddev: 0.00047441685960626515",
            "extra": "mean: 5.127334963414675 msec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 772.7499843700756,
            "unit": "iter/sec",
            "range": "stddev: 0.00032393169268691744",
            "extra": "mean: 1.2940796120690605 msec\nrounds: 348"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 414.33757292831024,
            "unit": "iter/sec",
            "range": "stddev: 0.0008318867641735",
            "extra": "mean: 2.4134909922181316 msec\nrounds: 257"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6365.5366940697095,
            "unit": "iter/sec",
            "range": "stddev: 0.000013520669773710724",
            "extra": "mean: 157.09594462500306 usec\nrounds: 1228"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.31728647650926,
            "unit": "iter/sec",
            "range": "stddev: 0.001827242145920156",
            "extra": "mean: 61.284699599999236 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.079535846372563,
            "unit": "iter/sec",
            "range": "stddev: 0.0028528759459182495",
            "extra": "mean: 196.8683813333314 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.2293552776326,
            "unit": "iter/sec",
            "range": "stddev: 0.01078279174803845",
            "extra": "mean: 309.6593326000004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 20.80644601082459,
            "unit": "iter/sec",
            "range": "stddev: 0.00020931241236390034",
            "extra": "mean: 48.062028444442085 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 262.0314388932878,
            "unit": "iter/sec",
            "range": "stddev: 0.00012308705458354384",
            "extra": "mean: 3.816335948936454 msec\nrounds: 235"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 267.86933892698,
            "unit": "iter/sec",
            "range": "stddev: 0.00008640685878001943",
            "extra": "mean: 3.7331633549616354 msec\nrounds: 262"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 233.86801503804958,
            "unit": "iter/sec",
            "range": "stddev: 0.00011179856458766723",
            "extra": "mean: 4.275916053921709 msec\nrounds: 204"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 78.42536635221951,
            "unit": "iter/sec",
            "range": "stddev: 0.00019906310143087767",
            "extra": "mean: 12.750976457143436 msec\nrounds: 70"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 48.521395989095545,
            "unit": "iter/sec",
            "range": "stddev: 0.0010974206665004375",
            "extra": "mean: 20.609464744681606 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 596.5631049582447,
            "unit": "iter/sec",
            "range": "stddev: 0.00006131704709811687",
            "extra": "mean: 1.676268598726019 msec\nrounds: 157"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.86743647999521,
            "unit": "iter/sec",
            "range": "stddev: 0.00033036121022950464",
            "extra": "mean: 67.26109113333317 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.956067913162422,
            "unit": "iter/sec",
            "range": "stddev: 0.0055406244959240875",
            "extra": "mean: 143.75937849999687 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 80.32196634503015,
            "unit": "iter/sec",
            "range": "stddev: 0.0004911711439023849",
            "extra": "mean: 12.449894412499951 msec\nrounds: 80"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8277434529435427,
            "unit": "iter/sec",
            "range": "stddev: 0.028984416861853293",
            "extra": "mean: 1.2081037867999982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 37.01451177878179,
            "unit": "iter/sec",
            "range": "stddev: 0.0005279906090864538",
            "extra": "mean: 27.016430906249056 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 231.4224326965209,
            "unit": "iter/sec",
            "range": "stddev: 0.0002681325394037238",
            "extra": "mean: 4.321102273224152 msec\nrounds: 183"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 269.41074438569484,
            "unit": "iter/sec",
            "range": "stddev: 0.00008047482526236741",
            "extra": "mean: 3.7118044504133665 msec\nrounds: 242"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2294eef80f90f7201b208207d802cb3678858f1d",
          "message": "feat(vectorize): trace streamlines through a u/v raster into line features (#1901)\n\npyramids could read and draw a vector field but not return its flow lines as\ndata. The nearest route was `analysis.plot_vector_field(kind=\"streamplot\")`,\nwhich on the ERA-Interim wind field hands back a matplotlib LineCollection of\n2687 two-point segments -- no time, no CRS, no link from one segment to the\nnext -- and needs the [viz] extra.\n\n`ds.vector.trace_streamlines(u_band, v_band, seeds=, duration=, step=, rng=)`\nfollows the flow with fourth-order Runge-Kutta over bilinearly interpolated\ncomponents and returns one LineString per path with a `timestamps` column, one\nvalue per vertex. That is the column `WebMap.trips()` reads, so the result\nanimates unchanged in Digital-Earth's web tier, which lists `streamlines` as\nabsent for exactly this reason.\n\nPlaced on `.vector`, not beside `plot_vector_field` as the issue suggests:\n`contour` is the structural twin -- it walks a band and emits derived lines --\nwhile `transect` on `.analysis` samples geometry the caller already has. This\nderives new geometry. The `u_band`/`v_band` names are kept so the pairing with\n`plot_vector_field` stays obvious.\n\nExecuted before and after, on the issue's own data:\n\n  # before\n  AttributeError: '_Vector' object has no attribute 'trace_streamlines'\n  # after\n  (2, 241, 480) 4326 fastest 78.72 m/s\n  -> FeatureCollection of 200 paths, EPSG:4326, LineStrings\n  -> first path: 166 vertices, timestamps 0.0 .. 86400.0 s\n\nBehaviour the two review rounds pinned down, each measured rather than\nreasoned:\n\n- the no-data domain is judged in stored units through `_domain_read`. A\n  `-9999` sentinel at `scale=0.01` reads back as `-99.99`, so comparing a\n  physical read against it counted every gap cell as data and let the\n  sentinel's magnitude set the default step\n- a seeds frame is read in the CRS it declares and reprojected into the\n  raster's, the policy `sample` already follows\n- both directions of the affine map carry the rotation terms. The inverse was\n  fixed first and the forward seed placement still divided by gt[1]/gt[5],\n  which put 15 of 30 seeds outside a rotated raster\n- the default step is half the SHORTER cell extent, so a 1000 m x 10 m raster\n  traces instead of returning nothing\n- a gap is any non-finite cell, not only NaN, and the step count is bounded by\n  `_MAX_STEPS`\n- on a projected CRS the components move a parcel in grid units, documented\n  rather than scale-corrected: #1894's own definition of done requires\n  36,000 m in EPSG:32633, and the scale-corrected figure there is 35,989\n\nNo new dependency -- the integrator is numpy, and scipy was already core.\n\nCloses #1894",
          "timestamp": "2026-12-23T13:52:00Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/2294eef80f90f7201b208207d802cb3678858f1d"
        },
        "date": 1798041312641,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5320.079475007434,
            "unit": "iter/sec",
            "range": "stddev: 0.0000218131469246032",
            "extra": "mean: 187.96711678796913 usec\nrounds: 411"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 35.473133273191706,
            "unit": "iter/sec",
            "range": "stddev: 0.0024103767969417085",
            "extra": "mean: 28.19034879999549 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 37.630269434363335,
            "unit": "iter/sec",
            "range": "stddev: 0.0005204761559737407",
            "extra": "mean: 26.574351314285746 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.8088951140217677,
            "unit": "iter/sec",
            "range": "stddev: 0.00037387547588390376",
            "extra": "mean: 262.5433282000017 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.503024979614658,
            "unit": "iter/sec",
            "range": "stddev: 0.0006308903711986639",
            "extra": "mean: 153.77458999999962 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 123.04114965138172,
            "unit": "iter/sec",
            "range": "stddev: 0.010690932274176777",
            "extra": "mean: 8.127362291667032 msec\nrounds: 96"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.684827085159306,
            "unit": "iter/sec",
            "range": "stddev: 0.046655847029629036",
            "extra": "mean: 271.38315500000374 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.664768610259136,
            "unit": "iter/sec",
            "range": "stddev: 0.0010597101566044503",
            "extra": "mean: 214.37290540000618 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.283004474217027,
            "unit": "iter/sec",
            "range": "stddev: 0.0009265928947319486",
            "extra": "mean: 304.5990366000012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 105.06167540588838,
            "unit": "iter/sec",
            "range": "stddev: 0.0006605870353156894",
            "extra": "mean: 9.518218666670464 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 36.64149212949281,
            "unit": "iter/sec",
            "range": "stddev: 0.0020300564040478483",
            "extra": "mean: 27.291465000004678 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 6.505946144176852,
            "unit": "iter/sec",
            "range": "stddev: 0.0010359529643573849",
            "extra": "mean: 153.70554533333328 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.700021486980479,
            "unit": "iter/sec",
            "range": "stddev: 0.005171548449333696",
            "extra": "mean: 93.45775625000148 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 124.89761352825923,
            "unit": "iter/sec",
            "range": "stddev: 0.0005671151681343727",
            "extra": "mean: 8.00655810588199 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 49.015263985502656,
            "unit": "iter/sec",
            "range": "stddev: 0.017216993761947283",
            "extra": "mean: 20.401807899999724 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 106.35185640042802,
            "unit": "iter/sec",
            "range": "stddev: 0.00006406540065709004",
            "extra": "mean: 9.402750773196427 msec\nrounds: 97"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 89.67136041865085,
            "unit": "iter/sec",
            "range": "stddev: 0.00006603728835671667",
            "extra": "mean: 11.151832595505141 msec\nrounds: 89"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 360.38372699779336,
            "unit": "iter/sec",
            "range": "stddev: 0.000029362089731096066",
            "extra": "mean: 2.7748200739544573 msec\nrounds: 311"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 239.75526654234116,
            "unit": "iter/sec",
            "range": "stddev: 0.0001486156216844309",
            "extra": "mean: 4.170919848483906 msec\nrounds: 99"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 848.154512768569,
            "unit": "iter/sec",
            "range": "stddev: 0.000010424619272700752",
            "extra": "mean: 1.1790304537032679 msec\nrounds: 540"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 533.45376697152,
            "unit": "iter/sec",
            "range": "stddev: 0.00031024952694711806",
            "extra": "mean: 1.8745766960783088 msec\nrounds: 306"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4267.919661350123,
            "unit": "iter/sec",
            "range": "stddev: 0.000016017218677033207",
            "extra": "mean: 234.30619115348063 usec\nrounds: 1266"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.662277144856617,
            "unit": "iter/sec",
            "range": "stddev: 0.0005153565476180344",
            "extra": "mean: 50.858809111109814 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.863620066237346,
            "unit": "iter/sec",
            "range": "stddev: 0.0017525954265547657",
            "extra": "mean: 170.54310966666955 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.370355318024995,
            "unit": "iter/sec",
            "range": "stddev: 0.002219108934934402",
            "extra": "mean: 228.81434739999804 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 27.71085759617429,
            "unit": "iter/sec",
            "range": "stddev: 0.0003811628815954822",
            "extra": "mean: 36.08693800000106 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 350.07633505763323,
            "unit": "iter/sec",
            "range": "stddev: 0.000024800079017431124",
            "extra": "mean: 2.856519849693266 msec\nrounds: 326"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 358.6048325766778,
            "unit": "iter/sec",
            "range": "stddev: 0.000024054514317555694",
            "extra": "mean: 2.7885848409089062 msec\nrounds: 352"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 307.8709994218184,
            "unit": "iter/sec",
            "range": "stddev: 0.00002922203749673603",
            "extra": "mean: 3.248113664093076 msec\nrounds: 259"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 106.72141833619162,
            "unit": "iter/sec",
            "range": "stddev: 0.00010962369098546778",
            "extra": "mean: 9.370190310344457 msec\nrounds: 87"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 49.34238849496166,
            "unit": "iter/sec",
            "range": "stddev: 0.000829921647481152",
            "extra": "mean: 20.266550333332766 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 887.2429276132623,
            "unit": "iter/sec",
            "range": "stddev: 0.00002018076631350083",
            "extra": "mean: 1.127087034314335 msec\nrounds: 204"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 20.944400156521475,
            "unit": "iter/sec",
            "range": "stddev: 0.0011867922001127867",
            "extra": "mean: 47.74545904999954 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.95603779098068,
            "unit": "iter/sec",
            "range": "stddev: 0.0005639197515869418",
            "extra": "mean: 100.4415633000022 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 108.49141405912965,
            "unit": "iter/sec",
            "range": "stddev: 0.0006168096243135206",
            "extra": "mean: 9.21731925675688 msec\nrounds: 74"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.2670310162850051,
            "unit": "iter/sec",
            "range": "stddev: 0.023417853084620202",
            "extra": "mean: 789.2466617999986 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 56.10882575530573,
            "unit": "iter/sec",
            "range": "stddev: 0.0012575423215510056",
            "extra": "mean: 17.82250807316955 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 282.78968798891236,
            "unit": "iter/sec",
            "range": "stddev: 0.0000306120160397799",
            "extra": "mean: 3.536196836283535 msec\nrounds: 226"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 390.87198297303536,
            "unit": "iter/sec",
            "range": "stddev: 0.00012794616148615017",
            "extra": "mean: 2.5583823951612974 msec\nrounds: 372"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "293fcf19d521847449aa21b1fcb3f6917b0dea03",
          "message": "feat(vectorize): trace particles through a flow that changes in time (#1912)\n\nAdds `ds.vector.trace_particles(u_bands, v_bands, times, *, seeds,\nduration, step, rng, wrap)`. Where `trace_streamlines` reads one band\npair and holds the field steady, this takes one pair per time step and\ninterpolates in time as well as between cells, so a parcel sees the\nflow as it changes while it moves. It returns the same shape the steady\ntracer does: one `LineString` per path with one timestamp per vertex. A\nnegative `duration` traces backwards from the last step.\n\n- carries a stage time through the shared `_integrate_paths` rather\n  than adding a second RK4 loop, so the two tracers cannot drift apart;\n  threading it leaves the steady path bit-identical (two schemes side\n  by side, max difference 0.000e+00)\n- samples the two bracketing steps at the parcels and blends the\n  readings, which is exact rather than approximate because both\n  operations are linear, and costs O(parcels) per stage instead of\n  O(cells): 12.88 s to 1.81 s on a 400x400 grid\n- accepts each component either as a band index or as an array the\n  caller already read, which is the only way a staggered pair reaches\n  the de-staggering, since a GDAL raster has one size for every band\n  while a WRF `U` of (60, 74) and `V` of (61, 73) do not\n- brings an Arakawa-C pair onto common cells, and refuses an array\n  that is neither the dataset's grid nor a single stagger of it\n- continues a path across the grid's longitude seam when the columns\n  close the globe, measured against the cell size rather than a fixed\n  number of degrees, and returns the crossing unwrapped so the line\n  stays continuous and its length and bounds are the path's\n- treats a gap in either component, at any time step, as a gap\n  throughout, since a parcel may pass that cell at any moment\n- lifts the CRS setup into a shared `_crs_scaling` and points\n  `trace_streamlines` at it, deleting its own copy of the same 28\n  lines; its output is identical to a verbatim transcription of the\n  deleted block across four CRSs, and that method's 53 exact-value\n  tests pass unchanged\n\nVerified against the issue's definition of done: a flow growing evenly\nfrom 0 to 10 m/s over 3600 s carries a parcel 18,000 m, against 0 m by\nthe first step alone and 36,000 m by the last; an unchanging flow\nreproduces `trace_streamlines` exactly, geometry and timestamps, to\n1e-9; and forwards then backwards closes on the start to within a\nmillimetre. The committed WRF fixture traces end to end, and an\nabsolute CF time origin gives the same path as a relative one.\n\nCloses #1909",
          "timestamp": "2026-12-23T18:26:35Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/293fcf19d521847449aa21b1fcb3f6917b0dea03"
        },
        "date": 1798059126955,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 6435.9613958663895,
            "unit": "iter/sec",
            "range": "stddev: 0.000017166775322731396",
            "extra": "mean: 155.37694191923958 usec\nrounds: 396"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 34.55220139676422,
            "unit": "iter/sec",
            "range": "stddev: 0.0015823228262761516",
            "extra": "mean: 28.94171600000135 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 49.044753364957764,
            "unit": "iter/sec",
            "range": "stddev: 0.0004386438328769572",
            "extra": "mean: 20.38954080487833 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.375638450196803,
            "unit": "iter/sec",
            "range": "stddev: 0.0030069124952896344",
            "extra": "mean: 296.24025640000013 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.19625604293849,
            "unit": "iter/sec",
            "range": "stddev: 0.001383824509607055",
            "extra": "mean: 161.38777885714413 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 123.45621747822018,
            "unit": "iter/sec",
            "range": "stddev: 0.01865217485829102",
            "extra": "mean: 8.100037571428246 msec\nrounds: 98"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.303009205149089,
            "unit": "iter/sec",
            "range": "stddev: 0.08603311719741336",
            "extra": "mean: 302.7542273999998 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.7160968205362632,
            "unit": "iter/sec",
            "range": "stddev: 0.07361091041194115",
            "extra": "mean: 269.09955479999894 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.6196597909416823,
            "unit": "iter/sec",
            "range": "stddev: 0.0009342355501859987",
            "extra": "mean: 276.269057799999 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 85.51676397951135,
            "unit": "iter/sec",
            "range": "stddev: 0.0002532086238330302",
            "extra": "mean: 11.693613666667583 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 27.562394761607713,
            "unit": "iter/sec",
            "range": "stddev: 0.0005189402375233042",
            "extra": "mean: 36.281317666668166 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.401599710762422,
            "unit": "iter/sec",
            "range": "stddev: 0.004268159013434189",
            "extra": "mean: 185.13034166666387 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.720991356737558,
            "unit": "iter/sec",
            "range": "stddev: 0.003391192670769618",
            "extra": "mean: 93.27495627272887 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 145.05458635794963,
            "unit": "iter/sec",
            "range": "stddev: 0.000296786584193879",
            "extra": "mean: 6.893956441558565 msec\nrounds: 77"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 63.83809958846192,
            "unit": "iter/sec",
            "range": "stddev: 0.001685109723584104",
            "extra": "mean: 15.664626711111238 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 100.95470726862828,
            "unit": "iter/sec",
            "range": "stddev: 0.0018360436456745497",
            "extra": "mean: 9.905432119565468 msec\nrounds: 92"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 91.19458056141988,
            "unit": "iter/sec",
            "range": "stddev: 0.00035961585753219313",
            "extra": "mean: 10.965563894737105 msec\nrounds: 95"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 524.5800621851074,
            "unit": "iter/sec",
            "range": "stddev: 0.00016406152611225572",
            "extra": "mean: 1.9062867083330595 msec\nrounds: 336"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 270.1709386388054,
            "unit": "iter/sec",
            "range": "stddev: 0.00023798193144423244",
            "extra": "mean: 3.701360350000158 msec\nrounds: 100"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 1003.4675941131034,
            "unit": "iter/sec",
            "range": "stddev: 0.0000692459641255306",
            "extra": "mean: 996.5443885448357 usec\nrounds: 646"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 762.8729214122906,
            "unit": "iter/sec",
            "range": "stddev: 0.000870571885236086",
            "extra": "mean: 1.3108343105804843 msec\nrounds: 293"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 7592.392633925446,
            "unit": "iter/sec",
            "range": "stddev: 0.000007193962360544484",
            "extra": "mean: 131.71078581100414 usec\nrounds: 1480"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 17.96022401944604,
            "unit": "iter/sec",
            "range": "stddev: 0.0006933772233650899",
            "extra": "mean: 55.678592812498984 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.665543264977741,
            "unit": "iter/sec",
            "range": "stddev: 0.0013685655222473911",
            "extra": "mean: 176.5055800000018 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.153239489131574,
            "unit": "iter/sec",
            "range": "stddev: 0.005021089039426579",
            "extra": "mean: 240.7759058000039 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 25.715473569738585,
            "unit": "iter/sec",
            "range": "stddev: 0.00041766479847666027",
            "extra": "mean: 38.887092523809415 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 342.4556731330692,
            "unit": "iter/sec",
            "range": "stddev: 0.00018523763239988982",
            "extra": "mean: 2.920085951128123 msec\nrounds: 266"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 353.54367547526715,
            "unit": "iter/sec",
            "range": "stddev: 0.0000534760531400954",
            "extra": "mean: 2.828504847825957 msec\nrounds: 322"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 313.3851238494346,
            "unit": "iter/sec",
            "range": "stddev: 0.00007416976483591479",
            "extra": "mean: 3.1909619311746544 msec\nrounds: 247"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 99.1462018991264,
            "unit": "iter/sec",
            "range": "stddev: 0.0001808902153340637",
            "extra": "mean: 10.086115058824168 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 49.15218669042868,
            "unit": "iter/sec",
            "range": "stddev: 0.001469428558652401",
            "extra": "mean: 20.34497480851098 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 810.4592232733922,
            "unit": "iter/sec",
            "range": "stddev: 0.00006154028960341698",
            "extra": "mean: 1.2338683690476924 msec\nrounds: 168"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 19.1318649635039,
            "unit": "iter/sec",
            "range": "stddev: 0.000549095048076835",
            "extra": "mean: 52.26881968420789 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.330407974253081,
            "unit": "iter/sec",
            "range": "stddev: 0.0005865708827765186",
            "extra": "mean: 107.17644960000285 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 99.77940482581678,
            "unit": "iter/sec",
            "range": "stddev: 0.00023443970595932246",
            "extra": "mean: 10.022108287233051 msec\nrounds: 94"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0228696981501568,
            "unit": "iter/sec",
            "range": "stddev: 0.07851753750545055",
            "extra": "mean: 977.641631000003 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 45.145372804087515,
            "unit": "iter/sec",
            "range": "stddev: 0.015477982361160058",
            "extra": "mean: 22.150664351352056 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 272.6474081777779,
            "unit": "iter/sec",
            "range": "stddev: 0.00007730024239762624",
            "extra": "mean: 3.667740715686382 msec\nrounds: 204"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 349.0737113402267,
            "unit": "iter/sec",
            "range": "stddev: 0.0000409646480283438",
            "extra": "mean: 2.8647244622364134 msec\nrounds: 331"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "3787fe48e228bd85664c1b3b334f063de1c51097",
          "message": "feat(cli): expose the uncovered class operations across the CLI groups (#1920)\n\nWire the remaining CLI-coverage gaps as ~42 thin forwarding verbs over\nexisting, already-tested library methods. No library behaviour change:\nCLI handlers + argparse registration + per-verb smoke tests + reference\ndocs only.\n\n- mesh: `advanced` selection parity with nc (reduce, cumulative, interp,\n  pad, rolling-exp, groupby-bins, assign/rename/drop/set/reset coords,\n  update); analysis stats/weighted/combine/extract-series; read mesh1d\n  and combine-partitions; inspect dim-values.\n- nc: whole-container reproject/resample, import bytes, calc curvefit\n  (named-model registry), advanced update/broadcast-like, inspect\n  curvilinear-coords.\n- raster: normalize, data-extent, fill-domain, extract-series,\n  change-no-data, streamlines, particles, set-metadata.\n- vector: tess geodesic-azimuth/geodesic-segmentize, inspect schema, plot.\n- collection: plot and animate.\n- Operations that are not CLI-shaped stay library-only (to_xarray /\n  from_xarray, open_arrow, collection curvefit/groupby/interp_like, nc\n  combine/chunk/broadcast-equals, raster fill_gaps/get-tile, mesh\n  voronoi); Mesh2d.aspect_ratios is deferred to a follow-up.\n\nCloses #1914, #1915, #1916, #1917, #1918, #1919\nRefs #1924",
          "timestamp": "2026-12-23T21:13:51Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/3787fe48e228bd85664c1b3b334f063de1c51097"
        },
        "date": 1798067311748,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4324.238911099628,
            "unit": "iter/sec",
            "range": "stddev: 0.000014001808285252476",
            "extra": "mean: 231.254567695869 usec\nrounds: 421"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 32.89019539854505,
            "unit": "iter/sec",
            "range": "stddev: 0.002957770605711055",
            "extra": "mean: 30.40419760000077 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 42.73557226246786,
            "unit": "iter/sec",
            "range": "stddev: 0.0007798762485298663",
            "extra": "mean: 23.399710055555783 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.318606113829944,
            "unit": "iter/sec",
            "range": "stddev: 0.0008109967917273002",
            "extra": "mean: 301.33133180000016 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.84274098458955,
            "unit": "iter/sec",
            "range": "stddev: 0.0018973216897990712",
            "extra": "mean: 171.15254683333347 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 109.02135391874842,
            "unit": "iter/sec",
            "range": "stddev: 0.0005593012585494378",
            "extra": "mean: 9.172514962025526 msec\nrounds: 79"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.0608846741274127,
            "unit": "iter/sec",
            "range": "stddev: 0.07905486713241314",
            "extra": "mean: 326.70293280000067 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.357412494297676,
            "unit": "iter/sec",
            "range": "stddev: 0.0751814157463826",
            "extra": "mean: 297.84841800000095 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.97867679011834,
            "unit": "iter/sec",
            "range": "stddev: 0.0009723006717512445",
            "extra": "mean: 335.71953940000014 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 94.20783535987297,
            "unit": "iter/sec",
            "range": "stddev: 0.0003846308347966645",
            "extra": "mean: 10.614828333333529 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 28.39435999041631,
            "unit": "iter/sec",
            "range": "stddev: 0.0008640520272707768",
            "extra": "mean: 35.21826166666623 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.307255902653855,
            "unit": "iter/sec",
            "range": "stddev: 0.01121933528853824",
            "extra": "mean: 188.4212893333365 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 11.246589390932435,
            "unit": "iter/sec",
            "range": "stddev: 0.0038664829548152846",
            "extra": "mean: 88.91584508333257 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 124.55367786896366,
            "unit": "iter/sec",
            "range": "stddev: 0.0009934219664018723",
            "extra": "mean: 8.028666974025825 msec\nrounds: 77"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 52.24627586194483,
            "unit": "iter/sec",
            "range": "stddev: 0.0009392092885395868",
            "extra": "mean: 19.140120200000332 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 89.87163329694606,
            "unit": "iter/sec",
            "range": "stddev: 0.00028894079487357046",
            "extra": "mean: 11.126981488095211 msec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 75.34092944719133,
            "unit": "iter/sec",
            "range": "stddev: 0.0004509730323875759",
            "extra": "mean: 13.272997922078057 msec\nrounds: 77"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 355.23607114433173,
            "unit": "iter/sec",
            "range": "stddev: 0.00027628043703654135",
            "extra": "mean: 2.8150294444442885 msec\nrounds: 279"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 231.45655464563313,
            "unit": "iter/sec",
            "range": "stddev: 0.00021384056290737975",
            "extra": "mean: 4.320465244680713 msec\nrounds: 94"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 514.8308238228614,
            "unit": "iter/sec",
            "range": "stddev: 0.00036127843679082533",
            "extra": "mean: 1.942385641509436 msec\nrounds: 318"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 603.5145831422329,
            "unit": "iter/sec",
            "range": "stddev: 0.0007547750261405314",
            "extra": "mean: 1.6569607892380052 msec\nrounds: 223"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 8323.815544458123,
            "unit": "iter/sec",
            "range": "stddev: 0.000007040753201372122",
            "extra": "mean: 120.13721287538449 usec\nrounds: 1165"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.591909468894126,
            "unit": "iter/sec",
            "range": "stddev: 0.00018146777411816542",
            "extra": "mean: 51.041477176468675 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.811373970382299,
            "unit": "iter/sec",
            "range": "stddev: 0.00021529854210116314",
            "extra": "mean: 172.07634633332938 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.881087945672548,
            "unit": "iter/sec",
            "range": "stddev: 0.002400156221906989",
            "extra": "mean: 257.65971139999806 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.484806264857248,
            "unit": "iter/sec",
            "range": "stddev: 0.0013666069769042268",
            "extra": "mean: 37.757497260869236 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 344.848077798118,
            "unit": "iter/sec",
            "range": "stddev: 0.00010067155535499956",
            "extra": "mean: 2.8998276759582895 msec\nrounds: 287"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 348.27516249369455,
            "unit": "iter/sec",
            "range": "stddev: 0.00011507692268819808",
            "extra": "mean: 2.87129289622571 msec\nrounds: 318"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 288.5900487339351,
            "unit": "iter/sec",
            "range": "stddev: 0.00019456780518498337",
            "extra": "mean: 3.4651229465016917 msec\nrounds: 243"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 98.94580646268363,
            "unit": "iter/sec",
            "range": "stddev: 0.0002189152860232606",
            "extra": "mean: 10.10654251807164 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 49.69010411638611,
            "unit": "iter/sec",
            "range": "stddev: 0.00026215721597447485",
            "extra": "mean: 20.124731428570986 msec\nrounds: 49"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 699.103979724132,
            "unit": "iter/sec",
            "range": "stddev: 0.000029761739352415078",
            "extra": "mean: 1.430402385056658 msec\nrounds: 174"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 17.93708586956482,
            "unit": "iter/sec",
            "range": "stddev: 0.0012891719767639137",
            "extra": "mean: 55.75041605263059 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.557363460648286,
            "unit": "iter/sec",
            "range": "stddev: 0.0010296562465650911",
            "extra": "mean: 116.85842311111116 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 81.01916185283949,
            "unit": "iter/sec",
            "range": "stddev: 0.0002780564680290005",
            "extra": "mean: 12.342759134146151 msec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.9776140793677233,
            "unit": "iter/sec",
            "range": "stddev: 0.09224316012351377",
            "extra": "mean: 1.0228985252 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 44.05668513252098,
            "unit": "iter/sec",
            "range": "stddev: 0.010581171232215573",
            "extra": "mean: 22.698030888888592 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 269.3681962223281,
            "unit": "iter/sec",
            "range": "stddev: 0.00008669528803760105",
            "extra": "mean: 3.7123907500001643 msec\nrounds: 212"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 295.3671889380774,
            "unit": "iter/sec",
            "range": "stddev: 0.00004599003863770522",
            "extra": "mean: 3.3856164037558223 msec\nrounds: 213"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798170165507,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4202.344589064578,
            "unit": "iter/sec",
            "range": "stddev: 0.000027493272012106476",
            "extra": "mean: 237.9623990384366 usec\nrounds: 416"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 35.14860605689901,
            "unit": "iter/sec",
            "range": "stddev: 0.0014059239320360906",
            "extra": "mean: 28.450630399999 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 40.04256912176133,
            "unit": "iter/sec",
            "range": "stddev: 0.0011279574346311058",
            "extra": "mean: 24.973422583331327 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.335713607387385,
            "unit": "iter/sec",
            "range": "stddev: 0.0005163879681823902",
            "extra": "mean: 299.78592820000074 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.694948532813825,
            "unit": "iter/sec",
            "range": "stddev: 0.0012406030317266073",
            "extra": "mean: 175.59421200000003 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 104.02283267309328,
            "unit": "iter/sec",
            "range": "stddev: 0.0005242217958091113",
            "extra": "mean: 9.613274069767392 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.010120919332694,
            "unit": "iter/sec",
            "range": "stddev: 0.07495632824581042",
            "extra": "mean: 332.21256779999635 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.2790630236903713,
            "unit": "iter/sec",
            "range": "stddev: 0.07309627458286166",
            "extra": "mean: 304.9651661999974 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.973039044185657,
            "unit": "iter/sec",
            "range": "stddev: 0.0029859648439352847",
            "extra": "mean: 336.3561611999984 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 89.15250028486838,
            "unit": "iter/sec",
            "range": "stddev: 0.0002364039421035102",
            "extra": "mean: 11.216735333330044 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 27.624220363926252,
            "unit": "iter/sec",
            "range": "stddev: 0.0001297442741482196",
            "extra": "mean: 36.20011666667248 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.08868839222918,
            "unit": "iter/sec",
            "range": "stddev: 0.002989141762618018",
            "extra": "mean: 196.51429266666773 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 11.070220445204676,
            "unit": "iter/sec",
            "range": "stddev: 0.005057832858750674",
            "extra": "mean: 90.33243781818032 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 118.13245722699341,
            "unit": "iter/sec",
            "range": "stddev: 0.000719112922420879",
            "extra": "mean: 8.465074065787729 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 51.84650089906509,
            "unit": "iter/sec",
            "range": "stddev: 0.0010049265470751057",
            "extra": "mean: 19.287704717948138 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 87.00201641284923,
            "unit": "iter/sec",
            "range": "stddev: 0.001190041238828567",
            "extra": "mean: 11.493986475608986 msec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 75.56496771008298,
            "unit": "iter/sec",
            "range": "stddev: 0.0003213335775963848",
            "extra": "mean: 13.233645567568546 msec\nrounds: 74"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 388.43345805158856,
            "unit": "iter/sec",
            "range": "stddev: 0.00016974167477040104",
            "extra": "mean: 2.574443522491794 msec\nrounds: 289"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 205.3399838847311,
            "unit": "iter/sec",
            "range": "stddev: 0.00016977792915714592",
            "extra": "mean: 4.869972136363643 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 425.50435829413817,
            "unit": "iter/sec",
            "range": "stddev: 0.0005047056093693487",
            "extra": "mean: 2.3501521911762193 msec\nrounds: 340"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 566.9646018582661,
            "unit": "iter/sec",
            "range": "stddev: 0.00025980542068542193",
            "extra": "mean: 1.7637785440615343 msec\nrounds: 261"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 8252.331853243631,
            "unit": "iter/sec",
            "range": "stddev: 0.000011352024535411074",
            "extra": "mean: 121.17787042300577 usec\nrounds: 1065"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.558022020013365,
            "unit": "iter/sec",
            "range": "stddev: 0.0002406790218365978",
            "extra": "mean: 51.12991482352962 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.753084306642822,
            "unit": "iter/sec",
            "range": "stddev: 0.00236943489030541",
            "extra": "mean: 173.81980633333427 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.8417259467070806,
            "unit": "iter/sec",
            "range": "stddev: 0.003138637950653003",
            "extra": "mean: 260.29967099999567 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 24.62056984142262,
            "unit": "iter/sec",
            "range": "stddev: 0.004264982496388348",
            "extra": "mean: 40.61644415384572 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 325.5224004113559,
            "unit": "iter/sec",
            "range": "stddev: 0.00011788595097124862",
            "extra": "mean: 3.0719852112675525 msec\nrounds: 213"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 331.7779272953958,
            "unit": "iter/sec",
            "range": "stddev: 0.00010554231496938604",
            "extra": "mean: 3.0140642813458114 msec\nrounds: 327"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 268.6447753548114,
            "unit": "iter/sec",
            "range": "stddev: 0.00014747142952234704",
            "extra": "mean: 3.7223876722681633 msec\nrounds: 238"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 98.39066667158515,
            "unit": "iter/sec",
            "range": "stddev: 0.000088573723282192",
            "extra": "mean: 10.163565649350318 msec\nrounds: 77"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 48.340288814053835,
            "unit": "iter/sec",
            "range": "stddev: 0.0012387408482680208",
            "extra": "mean: 20.686678225002098 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 697.2475811035829,
            "unit": "iter/sec",
            "range": "stddev: 0.000034240257174718835",
            "extra": "mean: 1.434210784090824 msec\nrounds: 176"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 17.90983606455437,
            "unit": "iter/sec",
            "range": "stddev: 0.0002359436728088201",
            "extra": "mean: 55.83524027777761 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.564589347154127,
            "unit": "iter/sec",
            "range": "stddev: 0.00036831907638312626",
            "extra": "mean: 116.75983044444314 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 80.10690169111895,
            "unit": "iter/sec",
            "range": "stddev: 0.00030356964801216433",
            "extra": "mean: 12.483318901233513 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.006540517798462,
            "unit": "iter/sec",
            "range": "stddev: 0.034160267495011463",
            "extra": "mean: 993.5019825999973 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 44.09960237704384,
            "unit": "iter/sec",
            "range": "stddev: 0.010847710835626332",
            "extra": "mean: 22.67594141666349 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 268.9984076303882,
            "unit": "iter/sec",
            "range": "stddev: 0.00007244452612419677",
            "extra": "mean: 3.7174941249987974 msec\nrounds: 216"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 296.0761066009366,
            "unit": "iter/sec",
            "range": "stddev: 0.00006593858073075499",
            "extra": "mean: 3.3775099635035413 msec\nrounds: 274"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798177791282,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2813.4534471042493,
            "unit": "iter/sec",
            "range": "stddev: 0.000016238306991940094",
            "extra": "mean: 355.435061855831 usec\nrounds: 388"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 30.516988422963593,
            "unit": "iter/sec",
            "range": "stddev: 0.002044543525005869",
            "extra": "mean: 32.76863319997574 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 36.303315008384644,
            "unit": "iter/sec",
            "range": "stddev: 0.0006648262234373955",
            "extra": "mean: 27.545693823526562 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.9562889990837316,
            "unit": "iter/sec",
            "range": "stddev: 0.00067530354904623",
            "extra": "mean: 338.2619223999882 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.85904952235375,
            "unit": "iter/sec",
            "range": "stddev: 0.0007025282409457606",
            "extra": "mean: 205.80156579997038 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 105.35835777309754,
            "unit": "iter/sec",
            "range": "stddev: 0.0006839848011764366",
            "extra": "mean: 9.491415974360816 msec\nrounds: 78"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.138364527574154,
            "unit": "iter/sec",
            "range": "stddev: 0.061730828300854856",
            "extra": "mean: 467.6471139999876 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.6032019010604226,
            "unit": "iter/sec",
            "range": "stddev: 0.05569850715790485",
            "extra": "mean: 384.14231320000454 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.5927710635222685,
            "unit": "iter/sec",
            "range": "stddev: 0.0019214914939773657",
            "extra": "mean: 627.8366194000228 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 77.45555406667127,
            "unit": "iter/sec",
            "range": "stddev: 0.00031163645909083095",
            "extra": "mean: 12.910630000002735 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 25.42168387606131,
            "unit": "iter/sec",
            "range": "stddev: 0.0008104143477198189",
            "extra": "mean: 39.33649733335187 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.589717025403926,
            "unit": "iter/sec",
            "range": "stddev: 0.00016533339906559175",
            "extra": "mean: 217.87835599995256 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.657332216793838,
            "unit": "iter/sec",
            "range": "stddev: 0.008138463091670312",
            "extra": "mean: 115.50902459999861 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 99.2486352138172,
            "unit": "iter/sec",
            "range": "stddev: 0.0013571979850496374",
            "extra": "mean: 10.075705301595743 msec\nrounds: 63"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 43.775289531980654,
            "unit": "iter/sec",
            "range": "stddev: 0.002104308560080422",
            "extra": "mean: 22.843937999985947 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 68.79322464850532,
            "unit": "iter/sec",
            "range": "stddev: 0.00030043631579484335",
            "extra": "mean: 14.536315241936071 msec\nrounds: 62"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 57.32317376538059,
            "unit": "iter/sec",
            "range": "stddev: 0.0003097668637653841",
            "extra": "mean: 17.444951741383413 msec\nrounds: 58"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 355.04118732699527,
            "unit": "iter/sec",
            "range": "stddev: 0.00007939070252047029",
            "extra": "mean: 2.81657462766142 msec\nrounds: 282"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 224.98878609579427,
            "unit": "iter/sec",
            "range": "stddev: 0.00030984020399999303",
            "extra": "mean: 4.444665964703798 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 942.6409552420905,
            "unit": "iter/sec",
            "range": "stddev: 0.00023323665681971003",
            "extra": "mean: 1.060849302631009 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 450.93787672457984,
            "unit": "iter/sec",
            "range": "stddev: 0.00011657169733733491",
            "extra": "mean: 2.217600364962848 msec\nrounds: 274"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6279.527536571095,
            "unit": "iter/sec",
            "range": "stddev: 0.000011124715380091544",
            "extra": "mean: 159.24764947301196 usec\nrounds: 1338"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.867773824602505,
            "unit": "iter/sec",
            "range": "stddev: 0.0003695541682034595",
            "extra": "mean: 59.28464600002219 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.14595030889576,
            "unit": "iter/sec",
            "range": "stddev: 0.00027089680188601404",
            "extra": "mean: 194.32756633333761 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.3122749886307825,
            "unit": "iter/sec",
            "range": "stddev: 0.006860111096395746",
            "extra": "mean: 301.907300400012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 19.97166167666863,
            "unit": "iter/sec",
            "range": "stddev: 0.005555844801611995",
            "extra": "mean: 50.07094633333509 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 271.15559670936193,
            "unit": "iter/sec",
            "range": "stddev: 0.00003936945266631576",
            "extra": "mean: 3.687919453389892 msec\nrounds: 236"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 277.69681190783245,
            "unit": "iter/sec",
            "range": "stddev: 0.00003714055472628834",
            "extra": "mean: 3.601049623615772 msec\nrounds: 271"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 244.52270227356874,
            "unit": "iter/sec",
            "range": "stddev: 0.00011148658201696516",
            "extra": "mean: 4.089599823255729 msec\nrounds: 215"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 81.61985842701105,
            "unit": "iter/sec",
            "range": "stddev: 0.0002080745221756881",
            "extra": "mean: 12.251920295772809 msec\nrounds: 71"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 48.59453283650178,
            "unit": "iter/sec",
            "range": "stddev: 0.002532580464839083",
            "extra": "mean: 20.578446620004343 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 608.0294283823359,
            "unit": "iter/sec",
            "range": "stddev: 0.0000267263761623576",
            "extra": "mean: 1.644657237496716 msec\nrounds: 160"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.80873833241987,
            "unit": "iter/sec",
            "range": "stddev: 0.00039464751686766713",
            "extra": "mean: 67.52769733332116 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.03789301979862,
            "unit": "iter/sec",
            "range": "stddev: 0.0015983797082894824",
            "extra": "mean: 142.0879796249892 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 81.36475743057484,
            "unit": "iter/sec",
            "range": "stddev: 0.00021678775418958586",
            "extra": "mean: 12.290333451227436 msec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8445014567828425,
            "unit": "iter/sec",
            "range": "stddev: 0.010165695929021838",
            "extra": "mean: 1.184130580199985 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 38.47571990896914,
            "unit": "iter/sec",
            "range": "stddev: 0.0006261495653682046",
            "extra": "mean: 25.99041687500403 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 236.4148093334244,
            "unit": "iter/sec",
            "range": "stddev: 0.00004517224221438451",
            "extra": "mean: 4.229853463154517 msec\nrounds: 190"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 271.6216830812144,
            "unit": "iter/sec",
            "range": "stddev: 0.00006734572830782767",
            "extra": "mean: 3.68159120677049 msec\nrounds: 266"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798179693517,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4933.701821424535,
            "unit": "iter/sec",
            "range": "stddev: 0.00003538759915775787",
            "extra": "mean: 202.6875632527108 usec\nrounds: 332"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 31.480278829891606,
            "unit": "iter/sec",
            "range": "stddev: 0.0027479292424093496",
            "extra": "mean: 31.765919400004353 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 35.95575633048592,
            "unit": "iter/sec",
            "range": "stddev: 0.0006129535237556636",
            "extra": "mean: 27.811958419356817 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.819757602231609,
            "unit": "iter/sec",
            "range": "stddev: 0.0016170787902795437",
            "extra": "mean: 261.7967169999929 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.235135581518214,
            "unit": "iter/sec",
            "range": "stddev: 0.00026968219282685126",
            "extra": "mean: 160.3814362857057 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 113.60686670864337,
            "unit": "iter/sec",
            "range": "stddev: 0.01351843493305608",
            "extra": "mean: 8.802284835164093 msec\nrounds: 91"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.6263026982041913,
            "unit": "iter/sec",
            "range": "stddev: 0.05881391017624054",
            "extra": "mean: 275.7629693999945 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.526317669372552,
            "unit": "iter/sec",
            "range": "stddev: 0.0021913249152655102",
            "extra": "mean: 220.93014079999875 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.2795545183800123,
            "unit": "iter/sec",
            "range": "stddev: 0.002910764086984475",
            "extra": "mean: 304.9194621999959 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 102.75192605915224,
            "unit": "iter/sec",
            "range": "stddev: 0.0006262309761345693",
            "extra": "mean: 9.73217766666797 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 34.13281643204314,
            "unit": "iter/sec",
            "range": "stddev: 0.0004935090946573788",
            "extra": "mean: 29.29731866665482 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 6.060531534433346,
            "unit": "iter/sec",
            "range": "stddev: 0.00007287663560961289",
            "extra": "mean: 165.0020290000024 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.411882831990948,
            "unit": "iter/sec",
            "range": "stddev: 0.0036142104795593042",
            "extra": "mean: 96.04410807692322 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 118.43916747071556,
            "unit": "iter/sec",
            "range": "stddev: 0.0005148625564519347",
            "extra": "mean: 8.443152897433638 msec\nrounds: 78"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 40.10758867165026,
            "unit": "iter/sec",
            "range": "stddev: 0.02160627114817266",
            "extra": "mean: 24.93293745945994 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 103.23921364830954,
            "unit": "iter/sec",
            "range": "stddev: 0.00029986136632972736",
            "extra": "mean: 9.686241929414136 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 87.55283605856154,
            "unit": "iter/sec",
            "range": "stddev: 0.00028834901599781465",
            "extra": "mean: 11.421674556962714 msec\nrounds: 79"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 363.99955085615414,
            "unit": "iter/sec",
            "range": "stddev: 0.000046988753461314964",
            "extra": "mean: 2.74725613712414 msec\nrounds: 299"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 233.3625490962604,
            "unit": "iter/sec",
            "range": "stddev: 0.00021461282639951014",
            "extra": "mean: 4.285177736842028 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 838.021235765223,
            "unit": "iter/sec",
            "range": "stddev: 0.00001233570759696349",
            "extra": "mean: 1.1932871833335694 msec\nrounds: 540"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 528.7447539684026,
            "unit": "iter/sec",
            "range": "stddev: 0.0003110801317954259",
            "extra": "mean: 1.8912717194727178 msec\nrounds: 303"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4122.824313246272,
            "unit": "iter/sec",
            "range": "stddev: 0.000017946852509470502",
            "extra": "mean: 242.55217395198915 usec\nrounds: 1121"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 18.59022626166516,
            "unit": "iter/sec",
            "range": "stddev: 0.000932586166629568",
            "extra": "mean: 53.79170677777583 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.757687193249415,
            "unit": "iter/sec",
            "range": "stddev: 0.0009877023530861203",
            "extra": "mean: 173.6808490000025 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.1795264006773305,
            "unit": "iter/sec",
            "range": "stddev: 0.002120849388262977",
            "extra": "mean: 239.26155839999979 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.257978308708722,
            "unit": "iter/sec",
            "range": "stddev: 0.0008820409492697424",
            "extra": "mean: 38.08366311538691 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 344.7748587778461,
            "unit": "iter/sec",
            "range": "stddev: 0.000042924870485039625",
            "extra": "mean: 2.9004435054945374 msec\nrounds: 273"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 353.25389849717806,
            "unit": "iter/sec",
            "range": "stddev: 0.00005323256505218761",
            "extra": "mean: 2.830825092813487 msec\nrounds: 334"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 303.5380769637974,
            "unit": "iter/sec",
            "range": "stddev: 0.000046971560100549716",
            "extra": "mean: 3.294479592157622 msec\nrounds: 255"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 103.72186294512788,
            "unit": "iter/sec",
            "range": "stddev: 0.00011121633095315415",
            "extra": "mean: 9.641168906974139 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 45.15882234658818,
            "unit": "iter/sec",
            "range": "stddev: 0.00030125375831370715",
            "extra": "mean: 22.144067272727533 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 866.6118012171751,
            "unit": "iter/sec",
            "range": "stddev: 0.000024192590713486896",
            "extra": "mean: 1.1539192041874786 msec\nrounds: 191"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 18.74915762625117,
            "unit": "iter/sec",
            "range": "stddev: 0.0007550306186215246",
            "extra": "mean: 53.33572952631614 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.304421312136611,
            "unit": "iter/sec",
            "range": "stddev: 0.0018425615224964365",
            "extra": "mean: 107.47578666666868 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 96.90331508443533,
            "unit": "iter/sec",
            "range": "stddev: 0.0007567052798225592",
            "extra": "mean: 10.319564393939093 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.1992355206463516,
            "unit": "iter/sec",
            "range": "stddev: 0.026336912161543317",
            "extra": "mean: 833.8645602000099 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 51.15507912897726,
            "unit": "iter/sec",
            "range": "stddev: 0.006054673775016085",
            "extra": "mean: 19.54840100000043 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 279.47609286299604,
            "unit": "iter/sec",
            "range": "stddev: 0.000035966665926958055",
            "extra": "mean: 3.5781235874448014 msec\nrounds: 223"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 390.33886874270235,
            "unit": "iter/sec",
            "range": "stddev: 0.00002712561806072835",
            "extra": "mean: 2.5618765643837658 msec\nrounds: 365"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798181456288,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4103.24610541186,
            "unit": "iter/sec",
            "range": "stddev: 0.000027941411956048676",
            "extra": "mean: 243.70948617512323 usec\nrounds: 434"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 36.48998645805367,
            "unit": "iter/sec",
            "range": "stddev: 0.0013066385103744855",
            "extra": "mean: 27.404778600001123 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 43.962091772326445,
            "unit": "iter/sec",
            "range": "stddev: 0.0006054009185340036",
            "extra": "mean: 22.746870307692838 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.4084830611374857,
            "unit": "iter/sec",
            "range": "stddev: 0.0023469125925055048",
            "extra": "mean: 293.3856445999993 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.926664332693511,
            "unit": "iter/sec",
            "range": "stddev: 0.004618317778028291",
            "extra": "mean: 168.72897533333506 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 112.92476921419633,
            "unit": "iter/sec",
            "range": "stddev: 0.014963705749891889",
            "extra": "mean: 8.855453121212003 msec\nrounds: 99"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.1302516349063247,
            "unit": "iter/sec",
            "range": "stddev: 0.065948196452189",
            "extra": "mean: 319.46313480000015 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.4065732292730093,
            "unit": "iter/sec",
            "range": "stddev: 0.06244445595198451",
            "extra": "mean: 293.5501257999988 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.008641241865048,
            "unit": "iter/sec",
            "range": "stddev: 0.0018957745105374596",
            "extra": "mean: 332.3759530000004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 93.91218340599717,
            "unit": "iter/sec",
            "range": "stddev: 0.0004888719252952223",
            "extra": "mean: 10.648245666665446 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 28.94349276042576,
            "unit": "iter/sec",
            "range": "stddev: 0.000505289945228536",
            "extra": "mean: 34.550080333334655 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.770019242360238,
            "unit": "iter/sec",
            "range": "stddev: 0.005348785766492815",
            "extra": "mean: 173.30964733333332 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 11.577244233928573,
            "unit": "iter/sec",
            "range": "stddev: 0.002461409009196508",
            "extra": "mean: 86.3763413636359 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 137.1857596737193,
            "unit": "iter/sec",
            "range": "stddev: 0.0007135562367354786",
            "extra": "mean: 7.289386320988315 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 53.00629197382811,
            "unit": "iter/sec",
            "range": "stddev: 0.0013122468645819867",
            "extra": "mean: 18.865684860464313 msec\nrounds: 43"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 99.17166863770038,
            "unit": "iter/sec",
            "range": "stddev: 0.00020689253525809454",
            "extra": "mean: 10.083525000000325 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 82.13922280457169,
            "unit": "iter/sec",
            "range": "stddev: 0.00031611151243218614",
            "extra": "mean: 12.174451691358616 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 463.2797265870675,
            "unit": "iter/sec",
            "range": "stddev: 0.00007424798898535383",
            "extra": "mean: 2.158523118131876 msec\nrounds: 364"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 243.39989959783296,
            "unit": "iter/sec",
            "range": "stddev: 0.00012172118638125563",
            "extra": "mean: 4.108465129411677 msec\nrounds: 85"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 725.6007807889375,
            "unit": "iter/sec",
            "range": "stddev: 0.00007030357097059113",
            "extra": "mean: 1.3781683075267799 msec\nrounds: 465"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 655.5587228553517,
            "unit": "iter/sec",
            "range": "stddev: 0.00053203099930322",
            "extra": "mean: 1.525416358803678 msec\nrounds: 301"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 8239.525157085103,
            "unit": "iter/sec",
            "range": "stddev: 0.000008177756632394202",
            "extra": "mean: 121.36621721946048 usec\nrounds: 1266"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.735952407662992,
            "unit": "iter/sec",
            "range": "stddev: 0.0007492145606978051",
            "extra": "mean: 50.66895072222226 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.824796838731279,
            "unit": "iter/sec",
            "range": "stddev: 0.0003209166362943806",
            "extra": "mean: 171.67980750000092 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.9362040949407855,
            "unit": "iter/sec",
            "range": "stddev: 0.004822483796344236",
            "extra": "mean: 254.05186720000188 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.751721260983665,
            "unit": "iter/sec",
            "range": "stddev: 0.001291124784910415",
            "extra": "mean: 37.38077225925873 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 355.5244560067212,
            "unit": "iter/sec",
            "range": "stddev: 0.000029503213029120933",
            "extra": "mean: 2.812746023809667 msec\nrounds: 294"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 364.0609501673534,
            "unit": "iter/sec",
            "range": "stddev: 0.000022173153869334885",
            "extra": "mean: 2.746792809117031 msec\nrounds: 351"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 322.669338101339,
            "unit": "iter/sec",
            "range": "stddev: 0.000028349063499614183",
            "extra": "mean: 3.099147895130759 msec\nrounds: 267"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 105.44229968527426,
            "unit": "iter/sec",
            "range": "stddev: 0.00006764513661686629",
            "extra": "mean: 9.483859921348593 msec\nrounds: 89"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 46.6739262643339,
            "unit": "iter/sec",
            "range": "stddev: 0.0016963538616645037",
            "extra": "mean: 21.425238458332885 msec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 710.6455318629767,
            "unit": "iter/sec",
            "range": "stddev: 0.000026248634433423657",
            "extra": "mean: 1.4071713043470107 msec\nrounds: 184"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 18.021789810285437,
            "unit": "iter/sec",
            "range": "stddev: 0.0005021716883906923",
            "extra": "mean: 55.48838436842037 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.616370757103121,
            "unit": "iter/sec",
            "range": "stddev: 0.000268186889131206",
            "extra": "mean: 116.0581442222208 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 90.88213561352305,
            "unit": "iter/sec",
            "range": "stddev: 0.00019193430687088723",
            "extra": "mean: 11.00326255813912 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.014453635114842,
            "unit": "iter/sec",
            "range": "stddev: 0.07754211086655878",
            "extra": "mean: 985.7522959999983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 46.68947216392077,
            "unit": "iter/sec",
            "range": "stddev: 0.010705697065774235",
            "extra": "mean: 21.418104631577922 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 277.640121034842,
            "unit": "iter/sec",
            "range": "stddev: 0.000025743313468953635",
            "extra": "mean: 3.6017849159290147 msec\nrounds: 226"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 300.10384870426776,
            "unit": "iter/sec",
            "range": "stddev: 0.0000315661955081327",
            "extra": "mean: 3.3321798581311532 msec\nrounds: 289"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1c772df5a4f0d5ab349251fb02acc2bc49a110f1",
          "message": "fix(io,errors)!: unify archive detection and complete the error facade (#1988)\n\nFour audit findings with two roots: the archive-detection vocabulary and\nthe public error facade. Each was verified against the code before any\nfix was written; #1960 reproduced with a different mechanism than its\ntitle stated.\n\n- Derive every archive matcher from the single vocabulary in\n  `base.remote`, so a newly supported extension is declared in one\n  place. The lookahead anchors a match to the end of a path segment\n  while still allowing the documented mid-path member form\n  (`bundle.zip/internal.asc`), and matching the longest extension first\n  makes the `zip -> tar -> gzip` precedence explicit rather than a\n  consequence of statement order. `.tgz` and every uppercase spelling\n  now resolve, and a directory merely named `data.zip.d` no longer\n  becomes an archive.\n- Classify archives for `load_resource` by that same vocabulary instead\n  of `sniff_format`, which knew only `.zip`, and route zip, tar and gzip\n  containers through one `_load_archive`. `_resource._is_archive` asks\n  the shared classifier rather than keeping a second suffix table -- the\n  drift that made `.tgz` an archive on one side and an unknown kind on\n  the other, which silently degraded a member listing to `[]`.\n- Validate tar members against the destination before extracting, and\n  refuse an escaping member by name, with `filter=\"data\"` as a second\n  guard (tarslip, CWE-22).\n- Re-export the ten `*Error` / `*Warning` classes that were unreachable\n  from `pyramids.errors` -- three more than reported -- which broke the\n  module's own documented `filterwarnings` recipe with AttributeError.\n  Five move back to `base/_errors.py`, and `NoMeshTopologyError` gains\n  `_PyramidsError` while staying a `ValueError`. A reachability guard\n  walks every such class and fails if one is unreachable.\n- Name `.tgz` in all nine places that list the recognised extensions,\n  including the refusal users read.\n\nBREAKING CHANGE: `load_resource` on an archive holding several readable\nmembers now reads the first and warns which ones it skipped, instead of\nextracting and returning the extraction directory `Path`. An archive\nwith no readable member still returns the directory. The member chosen\nis the first in sorted order, mirroring the multi-layer vector policy\nwhere `layer=None` reads the first and warns that others exist.\n\nCloses #1950, #1951, #1952, #1960",
          "timestamp": "2026-12-25T19:04:18Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/1c772df5a4f0d5ab349251fb02acc2bc49a110f1"
        },
        "date": 1798233699656,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 3393.1880301222072,
            "unit": "iter/sec",
            "range": "stddev: 0.000018105144959496697",
            "extra": "mean: 294.7081007956947 usec\nrounds: 377"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 29.09301834531793,
            "unit": "iter/sec",
            "range": "stddev: 0.0031476920930501046",
            "extra": "mean: 34.37250780000056 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 35.52347342307624,
            "unit": "iter/sec",
            "range": "stddev: 0.00026358885194506564",
            "extra": "mean: 28.150400387097132 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.6017629737399726,
            "unit": "iter/sec",
            "range": "stddev: 0.0015251907091984763",
            "extra": "mean: 384.3547664000013 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.7144339367621795,
            "unit": "iter/sec",
            "range": "stddev: 0.0004831998543859188",
            "extra": "mean: 212.11454299999986 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 110.06258087959924,
            "unit": "iter/sec",
            "range": "stddev: 0.00017338148473455383",
            "extra": "mean: 9.085740058139558 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.486645674553072,
            "unit": "iter/sec",
            "range": "stddev: 0.06631106418050287",
            "extra": "mean: 402.1481670000014 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.7869783473348035,
            "unit": "iter/sec",
            "range": "stddev: 0.06749942207140733",
            "extra": "mean: 358.81154260000017 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.2945856710526202,
            "unit": "iter/sec",
            "range": "stddev: 0.000568343044456766",
            "extra": "mean: 435.808526400001 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 73.51077462126969,
            "unit": "iter/sec",
            "range": "stddev: 0.000372490839930499",
            "extra": "mean: 13.603447999997798 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 23.883130860643405,
            "unit": "iter/sec",
            "range": "stddev: 0.0006192106066195018",
            "extra": "mean: 41.870557333330304 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.671572296154146,
            "unit": "iter/sec",
            "range": "stddev: 0.001811495589743093",
            "extra": "mean: 214.06069233333844 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.82725301536587,
            "unit": "iter/sec",
            "range": "stddev: 0.0040048252693171285",
            "extra": "mean: 113.28552588888859 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 109.13390382215387,
            "unit": "iter/sec",
            "range": "stddev: 0.0009046657749507272",
            "extra": "mean: 9.163055338234889 msec\nrounds: 68"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 44.89034114188705,
            "unit": "iter/sec",
            "range": "stddev: 0.0012612431407087038",
            "extra": "mean: 22.27650702941312 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 76.69328787905464,
            "unit": "iter/sec",
            "range": "stddev: 0.0012218304943734449",
            "extra": "mean: 13.038950704225913 msec\nrounds: 71"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 65.4298477773628,
            "unit": "iter/sec",
            "range": "stddev: 0.00022130033331782138",
            "extra": "mean: 15.283544650794322 msec\nrounds: 63"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 373.4782011506492,
            "unit": "iter/sec",
            "range": "stddev: 0.00005882185338526264",
            "extra": "mean: 2.677532442105321 msec\nrounds: 285"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 236.4423989836692,
            "unit": "iter/sec",
            "range": "stddev: 0.00018413753843826749",
            "extra": "mean: 4.229359896103358 msec\nrounds: 77"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 810.6182245528065,
            "unit": "iter/sec",
            "range": "stddev: 0.00007756157167222742",
            "extra": "mean: 1.2336263480279754 msec\nrounds: 431"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 522.1943603800021,
            "unit": "iter/sec",
            "range": "stddev: 0.0006986804782245497",
            "extra": "mean: 1.9149957867647165 msec\nrounds: 272"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6417.309942155581,
            "unit": "iter/sec",
            "range": "stddev: 0.000009467696949146924",
            "extra": "mean: 155.82853392056967 usec\nrounds: 1135"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 15.53839895320578,
            "unit": "iter/sec",
            "range": "stddev: 0.00022477119358101278",
            "extra": "mean: 64.35669485714206 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.54175016189878,
            "unit": "iter/sec",
            "range": "stddev: 0.0012057512286872017",
            "extra": "mean: 220.17943840000385 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.180461744664769,
            "unit": "iter/sec",
            "range": "stddev: 0.003314930687754064",
            "extra": "mean: 314.41975420000006 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 21.241020816808554,
            "unit": "iter/sec",
            "range": "stddev: 0.00009858846517645551",
            "extra": "mean: 47.07871663157897 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 273.60041112620013,
            "unit": "iter/sec",
            "range": "stddev: 0.000043390576700888185",
            "extra": "mean: 3.65496526808486 msec\nrounds: 235"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 281.1253236744537,
            "unit": "iter/sec",
            "range": "stddev: 0.000032597871659579104",
            "extra": "mean: 3.557132409593991 msec\nrounds: 271"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 248.49970122247015,
            "unit": "iter/sec",
            "range": "stddev: 0.00003114285304327349",
            "extra": "mean: 4.024149707547322 msec\nrounds: 212"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 82.17451022270264,
            "unit": "iter/sec",
            "range": "stddev: 0.00009286190175536327",
            "extra": "mean: 12.16922373239441 msec\nrounds: 71"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 39.73236489587632,
            "unit": "iter/sec",
            "range": "stddev: 0.0026234132217400714",
            "extra": "mean: 25.168398675000248 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 543.0408749189937,
            "unit": "iter/sec",
            "range": "stddev: 0.00007141760942976297",
            "extra": "mean: 1.8414820065785502 msec\nrounds: 152"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.226413122040384,
            "unit": "iter/sec",
            "range": "stddev: 0.0005529210636664384",
            "extra": "mean: 70.29178693333051 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.527355536746902,
            "unit": "iter/sec",
            "range": "stddev: 0.010046992960249706",
            "extra": "mean: 153.20139899999674 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 75.01879898763444,
            "unit": "iter/sec",
            "range": "stddev: 0.00023057483292348717",
            "extra": "mean: 13.32999212857077 msec\nrounds: 70"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8325870411636956,
            "unit": "iter/sec",
            "range": "stddev: 0.034372564349955434",
            "extra": "mean: 1.2010756240000007 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 36.97167224817792,
            "unit": "iter/sec",
            "range": "stddev: 0.014872658617581061",
            "extra": "mean: 27.04773517647104 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 214.81442071106306,
            "unit": "iter/sec",
            "range": "stddev: 0.00012913075621536816",
            "extra": "mean: 4.655180954285437 msec\nrounds: 175"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 233.25835607942497,
            "unit": "iter/sec",
            "range": "stddev: 0.00005102398846506717",
            "extra": "mean: 4.287091861607299 msec\nrounds: 224"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fed10bc3810953e36e32a912b58da91c1c4b4a49",
          "message": "fix(netcdf): keep every variable's dates and write every CF grid mapping (#2050)\n\nWhole-file operations and variable copies could lose a variable's dates\nor give it another variable's:\n\n- keep the time units in `to_crs`, `crop` and `resample`, which dropped\n  them on every file\n- write a variable whose dates differ from the container's on its own\n  time dimension, such as `time_2`, with a warning; `update`,\n  `variables.set` and `variables.add` could silently change its dates\n- keep the separate time axes of a grouped file apart in `cumsum`,\n  `pad`, `weighted` and the other whole-file operations\n- bring the dates along when `variables.add` copies into a container\n  that has no time dimension\n\nOther fixes:\n\n- write `sinusoidal`, `lambert_cylindrical_equal_area` and\n  `vertical_perspective` grids as such, not as `latitude_longitude`\n- accept grids named `yc`/`xc`, `ydim`/`xdim`, `north`/`east` and\n  similar, without attributes, in whole-file operations\n- refuse a bad `rolling_exp` or `coarsen` option on a mesh in the same\n  words as on a NetCDF cube\n\nDeclarations, docs and guards:\n\n- declare the `datetime64[ns]` range and the written CF version once;\n  files still claim `CF-1.8`\n- correct the public API page, state where an operation lives on each\n  class, and hold both with tests\n- document and type `shape` on `DatasetCollection`, and publish the\n  `attach_data` documentation\n\n`LabeledDataset.variables` is unchanged, since it is already deprecated\nin favour of `variable_names`.\n\nCloses #2027, #2028, #2029, #2030, #2031, #2032, #2033, #2035, #2036, #2037, #2038",
          "timestamp": "2026-12-26T00:40:07Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/fed10bc3810953e36e32a912b58da91c1c4b4a49"
        },
        "date": 1798253175292,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4196.430531770663,
            "unit": "iter/sec",
            "range": "stddev: 0.000029009399729873794",
            "extra": "mean: 238.29776102073467 usec\nrounds: 431"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 35.978399806414956,
            "unit": "iter/sec",
            "range": "stddev: 0.0021146394939643917",
            "extra": "mean: 27.79445459999863 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 44.02370531021098,
            "unit": "iter/sec",
            "range": "stddev: 0.0006274439169212165",
            "extra": "mean: 22.71503484210488 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.3104352074901087,
            "unit": "iter/sec",
            "range": "stddev: 0.0018648092233206595",
            "extra": "mean: 302.07508599999926 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.054726873632117,
            "unit": "iter/sec",
            "range": "stddev: 0.00024959774181453883",
            "extra": "mean: 165.1602162857131 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 113.29738853586724,
            "unit": "iter/sec",
            "range": "stddev: 0.014830681819261693",
            "extra": "mean: 8.82632877000006 msec\nrounds: 100"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.0855472707884544,
            "unit": "iter/sec",
            "range": "stddev: 0.07100867540237019",
            "extra": "mean: 324.0916155999997 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.425242614952388,
            "unit": "iter/sec",
            "range": "stddev: 0.0726609136998069",
            "extra": "mean: 291.9501222000008 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.9391173284457186,
            "unit": "iter/sec",
            "range": "stddev: 0.001594027884947566",
            "extra": "mean: 340.23820359999917 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 88.73970626801567,
            "unit": "iter/sec",
            "range": "stddev: 0.00041621428208520235",
            "extra": "mean: 11.268912666667555 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 27.40163777945019,
            "unit": "iter/sec",
            "range": "stddev: 0.0015003297508379494",
            "extra": "mean: 36.49416899999854 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 5.8624767310970745,
            "unit": "iter/sec",
            "range": "stddev: 0.004299693684282142",
            "extra": "mean: 170.57636999999914 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 11.404582254153963,
            "unit": "iter/sec",
            "range": "stddev: 0.0032004081679727165",
            "extra": "mean: 87.68405345454576 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 136.11195276002655,
            "unit": "iter/sec",
            "range": "stddev: 0.000363528019386932",
            "extra": "mean: 7.3468933456789 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 54.579508213364626,
            "unit": "iter/sec",
            "range": "stddev: 0.000630390164147971",
            "extra": "mean: 18.321894658536603 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 98.49926144694678,
            "unit": "iter/sec",
            "range": "stddev: 0.0007974586252234938",
            "extra": "mean: 10.152360386363053 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 80.67195281268754,
            "unit": "iter/sec",
            "range": "stddev: 0.0013189590927359122",
            "extra": "mean: 12.39588190361405 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 465.39326428316673,
            "unit": "iter/sec",
            "range": "stddev: 0.0001282722513758967",
            "extra": "mean: 2.1487203978774256 msec\nrounds: 377"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 252.21414098901784,
            "unit": "iter/sec",
            "range": "stddev: 0.00014005374256310563",
            "extra": "mean: 3.9648847446802873 msec\nrounds: 94"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 701.6788261278178,
            "unit": "iter/sec",
            "range": "stddev: 0.00048324075139951836",
            "extra": "mean: 1.4251534502166094 msec\nrounds: 462"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 669.141101552735,
            "unit": "iter/sec",
            "range": "stddev: 0.0000663607049348464",
            "extra": "mean: 1.494453109634889 msec\nrounds: 301"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 8264.739653076416,
            "unit": "iter/sec",
            "range": "stddev: 0.000008307508481015696",
            "extra": "mean: 120.99594687507987 usec\nrounds: 1280"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 19.73800551708355,
            "unit": "iter/sec",
            "range": "stddev: 0.0003669300643656462",
            "extra": "mean: 50.663680235294514 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.788472966910918,
            "unit": "iter/sec",
            "range": "stddev: 0.0021773435150346633",
            "extra": "mean: 172.75713399999879 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.954573835659105,
            "unit": "iter/sec",
            "range": "stddev: 0.003130961198114511",
            "extra": "mean: 252.87174839999693 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 26.942534920917055,
            "unit": "iter/sec",
            "range": "stddev: 0.0012391343596847213",
            "extra": "mean: 37.11603243478185 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 354.00267485149095,
            "unit": "iter/sec",
            "range": "stddev: 0.00002400968615743466",
            "extra": "mean: 2.8248374123712874 msec\nrounds: 291"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 347.92187708341515,
            "unit": "iter/sec",
            "range": "stddev: 0.00023653179603780696",
            "extra": "mean: 2.8742084527218377 msec\nrounds: 349"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 313.76780670208194,
            "unit": "iter/sec",
            "range": "stddev: 0.00006838436979770891",
            "extra": "mean: 3.187070115671509 msec\nrounds: 268"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 102.0489824934263,
            "unit": "iter/sec",
            "range": "stddev: 0.00014130660912630216",
            "extra": "mean: 9.79921578409091 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 50.44411147071114,
            "unit": "iter/sec",
            "range": "stddev: 0.0013699972299517286",
            "extra": "mean: 19.823919400000136 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 695.8669570893612,
            "unit": "iter/sec",
            "range": "stddev: 0.0001225841580941285",
            "extra": "mean: 1.437056307692424 msec\nrounds: 182"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 18.146047650810342,
            "unit": "iter/sec",
            "range": "stddev: 0.0002564705148610924",
            "extra": "mean: 55.108419157895426 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.299580642005479,
            "unit": "iter/sec",
            "range": "stddev: 0.006470661264096384",
            "extra": "mean: 120.48801537499898 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 93.90088667286763,
            "unit": "iter/sec",
            "range": "stddev: 0.0004035895583820806",
            "extra": "mean: 10.64952670238147 msec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0149202520951637,
            "unit": "iter/sec",
            "range": "stddev: 0.06634345476652533",
            "extra": "mean: 985.2990892000008 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 46.89548148880882,
            "unit": "iter/sec",
            "range": "stddev: 0.010512842062032639",
            "extra": "mean: 21.324016051282914 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 277.40600530480793,
            "unit": "iter/sec",
            "range": "stddev: 0.00006489151773135335",
            "extra": "mean: 3.604824628440256 msec\nrounds: 218"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 299.40685940419405,
            "unit": "iter/sec",
            "range": "stddev: 0.00013732742699994402",
            "extra": "mean: 3.3399368404249463 msec\nrounds: 282"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fed10bc3810953e36e32a912b58da91c1c4b4a49",
          "message": "fix(netcdf): keep every variable's dates and write every CF grid mapping (#2050)\n\nWhole-file operations and variable copies could lose a variable's dates\nor give it another variable's:\n\n- keep the time units in `to_crs`, `crop` and `resample`, which dropped\n  them on every file\n- write a variable whose dates differ from the container's on its own\n  time dimension, such as `time_2`, with a warning; `update`,\n  `variables.set` and `variables.add` could silently change its dates\n- keep the separate time axes of a grouped file apart in `cumsum`,\n  `pad`, `weighted` and the other whole-file operations\n- bring the dates along when `variables.add` copies into a container\n  that has no time dimension\n\nOther fixes:\n\n- write `sinusoidal`, `lambert_cylindrical_equal_area` and\n  `vertical_perspective` grids as such, not as `latitude_longitude`\n- accept grids named `yc`/`xc`, `ydim`/`xdim`, `north`/`east` and\n  similar, without attributes, in whole-file operations\n- refuse a bad `rolling_exp` or `coarsen` option on a mesh in the same\n  words as on a NetCDF cube\n\nDeclarations, docs and guards:\n\n- declare the `datetime64[ns]` range and the written CF version once;\n  files still claim `CF-1.8`\n- correct the public API page, state where an operation lives on each\n  class, and hold both with tests\n- document and type `shape` on `DatasetCollection`, and publish the\n  `attach_data` documentation\n\n`LabeledDataset.variables` is unchanged, since it is already deprecated\nin favour of `variable_names`.\n\nCloses #2027, #2028, #2029, #2030, #2031, #2032, #2033, #2035, #2036, #2037, #2038",
          "timestamp": "2026-12-26T00:40:07Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/fed10bc3810953e36e32a912b58da91c1c4b4a49"
        },
        "date": 1798254075450,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2932.204756853764,
            "unit": "iter/sec",
            "range": "stddev: 0.000018388653242854162",
            "extra": "mean: 341.0403034312628 usec\nrounds: 379"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 29.023676662108414,
            "unit": "iter/sec",
            "range": "stddev: 0.0009979437372714887",
            "extra": "mean: 34.45462860001953 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 37.232843474384595,
            "unit": "iter/sec",
            "range": "stddev: 0.0006292184256324707",
            "extra": "mean: 26.858007787881654 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0735484720140542,
            "unit": "iter/sec",
            "range": "stddev: 0.002123163806459155",
            "extra": "mean: 325.35683399999016 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.895423790542343,
            "unit": "iter/sec",
            "range": "stddev: 0.0007284367260570704",
            "extra": "mean: 204.27240679998704 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 109.8893649760374,
            "unit": "iter/sec",
            "range": "stddev: 0.0005961760741837749",
            "extra": "mean: 9.1000616867525 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.1798205220010223,
            "unit": "iter/sec",
            "range": "stddev: 0.055841798871357436",
            "extra": "mean: 458.75336520000474 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.561917827583216,
            "unit": "iter/sec",
            "range": "stddev: 0.06377784250461618",
            "extra": "mean: 390.3325817999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.6474466903154723,
            "unit": "iter/sec",
            "range": "stddev: 0.001772031683842904",
            "extra": "mean: 606.9999143999667 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 77.57671043717392,
            "unit": "iter/sec",
            "range": "stddev: 0.0003318811806993698",
            "extra": "mean: 12.89046666666612 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 24.95707424825742,
            "unit": "iter/sec",
            "range": "stddev: 0.0007660514781429498",
            "extra": "mean: 40.0687993333122 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.602447595437538,
            "unit": "iter/sec",
            "range": "stddev: 0.003610869715700444",
            "extra": "mean: 217.27569500004998 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.970579262955095,
            "unit": "iter/sec",
            "range": "stddev: 0.003992304889306034",
            "extra": "mean: 111.47552133334354 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 103.41502308447856,
            "unit": "iter/sec",
            "range": "stddev: 0.0010145351625583654",
            "extra": "mean: 9.66977495313337 msec\nrounds: 64"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 43.162223263980856,
            "unit": "iter/sec",
            "range": "stddev: 0.0012411586270533986",
            "extra": "mean: 23.168408028566642 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 67.91783136422616,
            "unit": "iter/sec",
            "range": "stddev: 0.00059280035816329",
            "extra": "mean: 14.723673885246022 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 56.54620607478852,
            "unit": "iter/sec",
            "range": "stddev: 0.0003301973061764654",
            "extra": "mean: 17.684652418190375 msec\nrounds: 55"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 347.7975196358062,
            "unit": "iter/sec",
            "range": "stddev: 0.00010751502064897677",
            "extra": "mean: 2.87523614615522 msec\nrounds: 260"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 217.38516313164973,
            "unit": "iter/sec",
            "range": "stddev: 0.00015986698817389017",
            "extra": "mean: 4.6001299518053775 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 909.5894148491828,
            "unit": "iter/sec",
            "range": "stddev: 0.0005784269533025438",
            "extra": "mean: 1.0993971386153478 msec\nrounds: 505"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 452.3081715856217,
            "unit": "iter/sec",
            "range": "stddev: 0.0007473829810698587",
            "extra": "mean: 2.2108820110288465 msec\nrounds: 272"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6300.487773952746,
            "unit": "iter/sec",
            "range": "stddev: 0.000008781624489467377",
            "extra": "mean: 158.7178700884342 usec\nrounds: 1324"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.62476802117108,
            "unit": "iter/sec",
            "range": "stddev: 0.0014528425468012555",
            "extra": "mean: 60.15121526667523 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.11694957103931,
            "unit": "iter/sec",
            "range": "stddev: 0.0008177830429611019",
            "extra": "mean: 195.42893400000594 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.8157979820921546,
            "unit": "iter/sec",
            "range": "stddev: 0.03591738725547414",
            "extra": "mean: 355.1391137999872 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 21.1196264495667,
            "unit": "iter/sec",
            "range": "stddev: 0.00015404118942293098",
            "extra": "mean: 47.34932231817559 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 270.50235800954215,
            "unit": "iter/sec",
            "range": "stddev: 0.00002583255777215546",
            "extra": "mean: 3.696825444918023 msec\nrounds: 236"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 276.95168346649007,
            "unit": "iter/sec",
            "range": "stddev: 0.000028874965627143883",
            "extra": "mean: 3.61073811678417 msec\nrounds: 274"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 247.76109544368452,
            "unit": "iter/sec",
            "range": "stddev: 0.00005235710211727834",
            "extra": "mean: 4.0361461843281905 msec\nrounds: 217"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 82.33036377608408,
            "unit": "iter/sec",
            "range": "stddev: 0.00006399597131403625",
            "extra": "mean: 12.14618707041942 msec\nrounds: 71"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 47.35273090948152,
            "unit": "iter/sec",
            "range": "stddev: 0.002333858939272696",
            "extra": "mean: 21.118106195640095 msec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 606.7078587112131,
            "unit": "iter/sec",
            "range": "stddev: 0.000023781021926081903",
            "extra": "mean: 1.6482397345638966 msec\nrounds: 162"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.96947783347591,
            "unit": "iter/sec",
            "range": "stddev: 0.00033051400830915833",
            "extra": "mean: 66.80259733333665 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.032615894124419,
            "unit": "iter/sec",
            "range": "stddev: 0.002431386994261128",
            "extra": "mean: 142.19459942856767 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 86.27637584644195,
            "unit": "iter/sec",
            "range": "stddev: 0.0006451784861266844",
            "extra": "mean: 11.590658395060995 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8356263147815324,
            "unit": "iter/sec",
            "range": "stddev: 0.0872279321904501",
            "extra": "mean: 1.1967071672000202 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 36.49818185361371,
            "unit": "iter/sec",
            "range": "stddev: 0.012086314096177846",
            "extra": "mean: 27.39862506057927 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 237.52624844510692,
            "unit": "iter/sec",
            "range": "stddev: 0.00029169451663079376",
            "extra": "mean: 4.210061020818519 msec\nrounds: 192"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 271.2965995558205,
            "unit": "iter/sec",
            "range": "stddev: 0.00013753009177003105",
            "extra": "mean: 3.6860027056632734 msec\nrounds: 265"
          }
        ]
      }
    ],
    "Benchmarks (windows-latest)": [
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "id": "9176b09f525d5a5e7da338eddb15e50e12808e3a",
          "message": "ci(benchmarks): measure on all three runner OSes, and stop gating the probe\n\nBoth limits were softer than they looked.\n\nThe import-timing job was dispatch-only on a cost assumption I never measured.\nThe legs take 26s (ubuntu), 55s (windows) and 37s (macos) -- ~2 min of runner\ntime, against the 434 job-minutes of a full bundle run. It now runs on the same\ntriggers as the benchmark job, which closes a real gap: only this job reports\nwall clock AGAINST cpu, the measurement that separates a loader or filesystem\nstall from a code regression. It carries the same workflow_run guard, so a\nfailed or cancelled bundle still does not start it.\n\nThe suite was ubuntu-only with no stated reason -- `runs-on: ubuntu-latest`\nhardcoded, no comment. The real obstacle was never the runners but the chart:\ngithub-action-benchmark keys its history by `name`, so three OSes appending\n`test_crop` to one series would interleave three machines' timings and make the\ntrend and the 150% alert meaningless. Each leg now passes\n`name: Benchmarks (<os>)`, which renders as three separate charts on the same\n`bench/` page.\n\n- `max-parallel: 1` on the matrix. This is load-bearing: every leg pushes the\n  history to the same `gh-pages` ref, and three concurrent pushes would collide.\n  `fail-fast: false` so one OS failing still records the others.\n- `cache: ${{ !startsWith(matrix.os, 'windows') }}`, matching tests.yml -- the\n  Windows leg pays a cold pixi install to keep the repo inside its 10 GB Actions\n  budget (#1795).\n- The artifact name gains the OS: upload-artifact v4+ rejects a duplicate name,\n  so one name across three legs would have failed the second and third uploads.\n- `e2e` is locked for win-64, osx-arm64 and linux-64, checked in pixi.lock\n  before adding the legs, so every leg can actually install its environment.\n\nRenaming the series away from the default `Benchmark` orphans the single\ndatapoint recorded under that name. Nothing is lost: the suite only began\npassing on 2026-12-15, so there is no history behind it.\n\nVerified: actionlint clean and `SKIP=<lint.yml's set> pre-commit run --all-files`\nexits 0 with every hook passing.",
          "timestamp": "2026-12-15T17:30:48Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/9176b09f525d5a5e7da338eddb15e50e12808e3a"
        },
        "date": 1797356153590,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4269.542990346719,
            "unit": "iter/sec",
            "range": "stddev: 0.0000546256727990099",
            "extra": "mean: 234.21710526418482 usec\nrounds: 304"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 28.346615612502486,
            "unit": "iter/sec",
            "range": "stddev: 0.004127134509201888",
            "extra": "mean: 35.2775800000245 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 22.449994423211972,
            "unit": "iter/sec",
            "range": "stddev: 0.0027546886431381442",
            "extra": "mean: 44.54344090910147 msec\nrounds: 22"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0024346141799296,
            "unit": "iter/sec",
            "range": "stddev: 0.011824102877720155",
            "extra": "mean: 333.0630400000018 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 4.356738458454565,
            "unit": "iter/sec",
            "range": "stddev: 0.0361370584333378",
            "extra": "mean: 229.5295000000351 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 113.42558499680148,
            "unit": "iter/sec",
            "range": "stddev: 0.0011727709528127424",
            "extra": "mean: 8.816353030299112 msec\nrounds: 66"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.755227010041266,
            "unit": "iter/sec",
            "range": "stddev: 0.08904401095589229",
            "extra": "mean: 362.94650000002093 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.671846914714225,
            "unit": "iter/sec",
            "range": "stddev: 0.09192355814755172",
            "extra": "mean: 374.27293999999165 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.34292013578746,
            "unit": "iter/sec",
            "range": "stddev: 0.012673322160258951",
            "extra": "mean: 744.6459200000163 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 35.22549010399306,
            "unit": "iter/sec",
            "range": "stddev: 0.0013712803299733762",
            "extra": "mean: 28.38853333332736 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 14.98399709110792,
            "unit": "iter/sec",
            "range": "stddev: 0.0036610162009609822",
            "extra": "mean: 66.73786666666122 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.6708464555897797,
            "unit": "iter/sec",
            "range": "stddev: 0.009923950290206835",
            "extra": "mean: 272.41673333332983 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 9.521412848175629,
            "unit": "iter/sec",
            "range": "stddev: 0.002706297503187937",
            "extra": "mean: 105.02642999999807 msec\nrounds: 10"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 55.00450795717876,
            "unit": "iter/sec",
            "range": "stddev: 0.0008964061923472812",
            "extra": "mean: 18.180328070173886 msec\nrounds: 57"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 31.291443053590132,
            "unit": "iter/sec",
            "range": "stddev: 0.007347127933471123",
            "extra": "mean: 31.95761851849999 msec\nrounds: 27"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 46.20176773988485,
            "unit": "iter/sec",
            "range": "stddev: 0.0022989438133765513",
            "extra": "mean: 21.644193478266516 msec\nrounds: 46"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 43.92952386487621,
            "unit": "iter/sec",
            "range": "stddev: 0.0017837475418402964",
            "extra": "mean: 22.763734090902556 msec\nrounds: 44"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 213.6545058619006,
            "unit": "iter/sec",
            "range": "stddev: 0.000566397246685175",
            "extra": "mean: 4.680453594769341 msec\nrounds: 153"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 133.8184271052493,
            "unit": "iter/sec",
            "range": "stddev: 0.0009409383732049199",
            "extra": "mean: 7.4728123893841 msec\nrounds: 113"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 339.6801516397158,
            "unit": "iter/sec",
            "range": "stddev: 0.00024203431023615927",
            "extra": "mean: 2.943945930231029 msec\nrounds: 344"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 363.2244845920287,
            "unit": "iter/sec",
            "range": "stddev: 0.0008703617534779159",
            "extra": "mean: 2.753118367345729 msec\nrounds: 245"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2901.8479940125685,
            "unit": "iter/sec",
            "range": "stddev: 0.00003660387551714538",
            "extra": "mean: 344.6079884485048 usec\nrounds: 1039"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.744069227420926,
            "unit": "iter/sec",
            "range": "stddev: 0.001783115312871988",
            "extra": "mean: 59.72263888889984 msec\nrounds: 18"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.076564401972125,
            "unit": "iter/sec",
            "range": "stddev: 0.04908205335436516",
            "extra": "mean: 245.3045999999972 msec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.2998504545242375,
            "unit": "iter/sec",
            "range": "stddev: 0.1295923355613794",
            "extra": "mean: 434.8108799999636 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 13.097745066014316,
            "unit": "iter/sec",
            "range": "stddev: 0.013313972803978981",
            "extra": "mean: 76.34901999999784 msec\nrounds: 15"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 168.37140621286065,
            "unit": "iter/sec",
            "range": "stddev: 0.0003609916292052736",
            "extra": "mean: 5.939250746268445 msec\nrounds: 134"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 172.39094917972966,
            "unit": "iter/sec",
            "range": "stddev: 0.0004171417410922637",
            "extra": "mean: 5.800768571425579 msec\nrounds: 175"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 164.45369656669249,
            "unit": "iter/sec",
            "range": "stddev: 0.0004251454027845044",
            "extra": "mean: 6.080738961039167 msec\nrounds: 154"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 51.44892768941115,
            "unit": "iter/sec",
            "range": "stddev: 0.002646075567855996",
            "extra": "mean: 19.43675106382854 msec\nrounds: 47"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 39.20091949676126,
            "unit": "iter/sec",
            "range": "stddev: 0.00207040782567876",
            "extra": "mean: 25.509605714289915 msec\nrounds: 35"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 217.60527073477928,
            "unit": "iter/sec",
            "range": "stddev: 0.000492624948467748",
            "extra": "mean: 4.595476923069642 msec\nrounds: 52"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 15.601782310898779,
            "unit": "iter/sec",
            "range": "stddev: 0.006056292747209192",
            "extra": "mean: 64.09524117648022 msec\nrounds: 17"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.617654903424816,
            "unit": "iter/sec",
            "range": "stddev: 0.00856343677186824",
            "extra": "mean: 116.04084999999031 msec\nrounds: 8"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 64.87268259036327,
            "unit": "iter/sec",
            "range": "stddev: 0.0018545268050501043",
            "extra": "mean: 15.414808823530112 msec\nrounds: 68"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.9655407766022446,
            "unit": "iter/sec",
            "range": "stddev: 0.03119952785352271",
            "extra": "mean: 1.0356890399999656 sec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 31.049283018838246,
            "unit": "iter/sec",
            "range": "stddev: 0.002979401760625583",
            "extra": "mean: 32.20686285713197 msec\nrounds: 35"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 143.95059918494863,
            "unit": "iter/sec",
            "range": "stddev: 0.0008220532504179551",
            "extra": "mean: 6.946827631576537 msec\nrounds: 152"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 351.6382695666413,
            "unit": "iter/sec",
            "range": "stddev: 0.00036522068339611365",
            "extra": "mean: 2.8438315352660535 msec\nrounds: 241"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d6523c77bdb1625269d1c0d06192011428acd272",
          "message": "feat(ugrid): add neighbour_lists, boundary_vertex_mask, aspect_ratios and laplacian_smooth to Mesh2d (#1833)\n\nFour topology operations that follow from a topology Mesh2d already\nholds, so downstream packages stop carrying a parallel triangle-mesh\ntype to get them.\n\n- neighbour_lists() gives the per-node 1-ring as a list of lists\n- boundary_vertex_mask() gives a boolean (n_node,) mask, True where a\n  node is an endpoint of an edge with a face on only one side\n- aspect_ratios() gives per-triangle circumradius / (2 * inradius):\n  equilateral scores 1.0, a degenerate triangle inf, and a face that is\n  not a triangle is refused by name\n- laplacian_smooth(n_iterations, relaxation, hold_boundary) relaxes\n  each interior node toward its 1-ring centroid and returns a new mesh,\n  sharing no array with the receiver\n\nThe numerics follow digital-rivers' interop.Mesh, whose tests are the\noracle: equilateral 1.0, the 3-4-5 right triangle 1.25, collinear inf.\n\nThe 1-ring and the boundary are read from graph.node_node_connectivity\nand graph.exterior_edges rather than derived a second time, so\nds.topology and ds.mesh cannot answer one question two ways -- on a mesh\ndeclaring an edge no face implies, a face-derived reading called that\nnode isolated while the graph family called it adjacent. Smoothing is\nvectorized over a padded ring table, takes the longitude centroid\ncircularly so a ring straddling the +/-180 seam does not collapse toward\nlongitude 0, carries every connectivity table forward as a detached\ncopy, and recomputes stored edge centres as the midpoints of their moved\nnodes, indexed by the edge table the result actually carries.\n\nVertical smoothing is deliberately absent. Mesh2d holds no vertical\ncoordinate, and Mesh3d is not an alternative home: it models polyhedral\ncells with no faces, so a triangle quality measure does not apply to it.\nA triangle surface carrying a per-node elevation is a type this package\ndoes not have, and adding one is a separate design question.\n\nCloses #1829\nRefs serapeum-org/digital-rivers#109",
          "timestamp": "2026-12-16T17:29:40Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/d6523c77bdb1625269d1c0d06192011428acd272"
        },
        "date": 1797451170013,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2490.2854610989893,
            "unit": "iter/sec",
            "range": "stddev: 0.00005647908946254773",
            "extra": "mean: 401.5603896103901 usec\nrounds: 308"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 17.178854204778965,
            "unit": "iter/sec",
            "range": "stddev: 0.00335852882301626",
            "extra": "mean: 58.21110000001113 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 12.466545306446724,
            "unit": "iter/sec",
            "range": "stddev: 0.0018650367077894857",
            "extra": "mean: 80.21468461538242 msec\nrounds: 13"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.1627989837093744,
            "unit": "iter/sec",
            "range": "stddev: 0.036720685212860524",
            "extra": "mean: 462.3638200000073 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 3.160759849196319,
            "unit": "iter/sec",
            "range": "stddev: 0.053503256927090174",
            "extra": "mean: 316.37962000000357 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 92.21451574627777,
            "unit": "iter/sec",
            "range": "stddev: 0.0005239261695759659",
            "extra": "mean: 10.844279687499903 msec\nrounds: 64"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.8759799415722294,
            "unit": "iter/sec",
            "range": "stddev: 0.06382743258327925",
            "extra": "mean: 533.05474 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.0469816682147424,
            "unit": "iter/sec",
            "range": "stddev: 0.07513536026627535",
            "extra": "mean: 488.5241599999972 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.905537136829581,
            "unit": "iter/sec",
            "range": "stddev: 0.008329058769629756",
            "extra": "mean: 1.1043169399999955 sec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 35.776383293876265,
            "unit": "iter/sec",
            "range": "stddev: 0.000990697269572198",
            "extra": "mean: 27.95139999998734 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.928876371470936,
            "unit": "iter/sec",
            "range": "stddev: 0.0077492529968974325",
            "extra": "mean: 71.79330000000543 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.2646579878998114,
            "unit": "iter/sec",
            "range": "stddev: 0.0048512542738853685",
            "extra": "mean: 306.31080000000566 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.183012579250787,
            "unit": "iter/sec",
            "range": "stddev: 0.015903184742671703",
            "extra": "mean: 161.73345714285657 msec\nrounds: 7"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 30.689049725082864,
            "unit": "iter/sec",
            "range": "stddev: 0.009667866831159482",
            "extra": "mean: 32.58491250000084 msec\nrounds: 32"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 20.289973022222927,
            "unit": "iter/sec",
            "range": "stddev: 0.0011456634244514455",
            "extra": "mean: 49.28542777778628 msec\nrounds: 18"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 33.66939813910636,
            "unit": "iter/sec",
            "range": "stddev: 0.0009788068026114806",
            "extra": "mean: 29.70056060605726 msec\nrounds: 33"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 30.213710639466193,
            "unit": "iter/sec",
            "range": "stddev: 0.0010236377843578282",
            "extra": "mean: 33.097556666666605 msec\nrounds: 30"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 142.18392841290415,
            "unit": "iter/sec",
            "range": "stddev: 0.00028984362693405054",
            "extra": "mean: 7.033143697478844 msec\nrounds: 119"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 60.23899301174017,
            "unit": "iter/sec",
            "range": "stddev: 0.0005940323923797788",
            "extra": "mean: 16.600543103453052 msec\nrounds: 58"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 161.40995846346988,
            "unit": "iter/sec",
            "range": "stddev: 0.0001226509856586039",
            "extra": "mean: 6.195404605263676 msec\nrounds: 152"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 247.6755942099178,
            "unit": "iter/sec",
            "range": "stddev: 0.00013615072838038037",
            "extra": "mean: 4.037539520960829 msec\nrounds: 167"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1676.8335601942483,
            "unit": "iter/sec",
            "range": "stddev: 0.00005499414097313691",
            "extra": "mean: 596.362109954525 usec\nrounds: 673"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 10.889187274618202,
            "unit": "iter/sec",
            "range": "stddev: 0.0015235110822143516",
            "extra": "mean: 91.8342181818213 msec\nrounds: 11"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.195219329422566,
            "unit": "iter/sec",
            "range": "stddev: 0.0010582073015407614",
            "extra": "mean: 238.36656000000858 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.2406374739088655,
            "unit": "iter/sec",
            "range": "stddev: 0.007796314132831876",
            "extra": "mean: 446.30156000000625 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.840333722442182,
            "unit": "iter/sec",
            "range": "stddev: 0.021708794565685127",
            "extra": "mean: 67.38392941175964 msec\nrounds: 17"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 186.13456393995423,
            "unit": "iter/sec",
            "range": "stddev: 0.00017443285067527808",
            "extra": "mean: 5.372457317076227 msec\nrounds: 164"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 188.6797644490458,
            "unit": "iter/sec",
            "range": "stddev: 0.00023617179211138115",
            "extra": "mean: 5.299985416666431 msec\nrounds: 192"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 192.62922584796326,
            "unit": "iter/sec",
            "range": "stddev: 0.00008388771534277276",
            "extra": "mean: 5.1913202453986464 msec\nrounds: 163"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 67.96528281072801,
            "unit": "iter/sec",
            "range": "stddev: 0.0001615138947662745",
            "extra": "mean: 14.713394230769747 msec\nrounds: 52"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 28.579112853302863,
            "unit": "iter/sec",
            "range": "stddev: 0.0018606968416574879",
            "extra": "mean: 34.990589285714336 msec\nrounds: 28"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 215.84907832460053,
            "unit": "iter/sec",
            "range": "stddev: 0.00014109913020811458",
            "extra": "mean: 4.632866666663126 msec\nrounds: 45"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 8.844500415937645,
            "unit": "iter/sec",
            "range": "stddev: 0.001095400608742337",
            "extra": "mean: 113.06461111110542 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.7240346506050646,
            "unit": "iter/sec",
            "range": "stddev: 0.005766657279830814",
            "extra": "mean: 211.6834600000061 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 40.896340046882656,
            "unit": "iter/sec",
            "range": "stddev: 0.00031323645430478237",
            "extra": "mean: 24.45206585365884 msec\nrounds: 41"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7407102344525685,
            "unit": "iter/sec",
            "range": "stddev: 0.07152776737307305",
            "extra": "mean: 1.3500555999999961 sec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 28.349099313675573,
            "unit": "iter/sec",
            "range": "stddev: 0.0010863303124122418",
            "extra": "mean: 35.27448928571784 msec\nrounds: 28"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 122.63734332088605,
            "unit": "iter/sec",
            "range": "stddev: 0.00047127266580662447",
            "extra": "mean: 8.154123148146285 msec\nrounds: 108"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 269.6426363914179,
            "unit": "iter/sec",
            "range": "stddev: 0.00020219848901514576",
            "extra": "mean: 3.7086123076929964 msec\nrounds: 260"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4",
          "message": "refactor(ugrid)!: give MeshDataset the raster bounding-box surface and make it a SpatialObject (#1867)\n\nMeasuring it found a larger consequence than the issue recorded.\n`pyramids.base.protocols.SpatialObject` is the contract Dataset and\nFeatureCollection both satisfy so callers can write utilities taking either,\nand its members are exactly epsg, plot, read_file, top_left_corner and\ntotal_bounds. MeshDataset carried two of the five, so\n`isinstance(mesh, SpatialObject)` was False while NetCDFBase was True.\n\nThe mesh now follows the shape Dataset already settled on -- one private box\nhelper, with total_bounds, top_left_corner and bounds all derived from it so\nthe three cannot drift:\n\n- total_bounds returns the canonical `[minx, miny, maxx, maxy]` ndarray\n- top_left_corner returns the NW corner `[minx, maxy]`\n- plot is a flat facade over glyph.plot, as Dataset keeps one over its own\n  engine, because a runtime_checkable protocol resolves attributes on the\n  object itself\n- bounds returns a one-row GeoDataFrame whose polygon carries the mesh CRS\n- time_values is renamed time_stamp, the old name kept as a deprecated alias\n\nEvery consumer was enumerated and migrated rather than left to break, several\noutside the ugrid tree: cli_ugrid.py built `pyramids mesh info --json` with\n`[float(v) for v in bounds]`, and iterating a GeoDataFrame yields column\nnames, so that raised ValueError on every invocation; four example notebooks\nthe nbval CI step executes on every matrix leg; tests under tests/netcdf/ugrid,\ntests/cli and tests/netcdf/samples; engines/glyph.py, engines/selection.py and\nthe summary line. Mesh2d.bounds and raster Dataset.bounds receivers are\ndeliberately untouched -- several notebooks and tests bind `mesh = ds.mesh`,\na Mesh2d, whose tuple is unchanged.\n\nThe parity guard gains the sweep #1855 asked for by name: it compared\nparameter names, and a property has none, so a shared name could return\nincompatible types with nothing failing. PROPERTY_RETURN_DIVERGENCE records\nthe thirteen shared properties that legitimately differ -- ten parallel engine\nand metadata types, three real and belonging to the other class -- and the\nsweep fails if MeshDataset.bounds is annotated back to tuple. The rename also\nturned a naming divergence into a semantic one, since the two classes'\ntime_stamp return different element types; that is pinned rather than aligned,\nbecause #1381 made the mesh's decoded objects deliberate.\n\nDocs carry both breaks: a docs/migration.md entry under netcdf -> unreleased\nwith before/after snippets, and the UGRID reference pages, whose decoded-dates\nadmonition was written entirely around the old name.\n\nBREAKING CHANGE: MeshDataset.bounds now returns a geopandas.GeoDataFrame with\na single polygon instead of an (xmin, ymin, xmax, ymax) tuple, matching\nDataset.bounds and the geopandas convention. Callers wanting the four numbers\nshould use MeshDataset.total_bounds, which returns them as a NumPy array and\nis the SpatialObject member. Mesh2d.bounds is unchanged. Separately,\nMeshDataset.time_values is deprecated in favour of MeshDataset.time_stamp,\nwhich matches NetCDFBase.time_stamp; the old name still returns the same value\nbut emits a DeprecationWarning. Note that NetCDFBase.get_time_values is\nunrelated -- it returns the raw, undecoded offsets, which is why the mesh's\nuse of that word for the parsed stamps was the collision this removes.\n\nCloses #1855",
          "timestamp": "2026-12-21T14:55:21Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4"
        },
        "date": 1797875866335,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1930.2201542307298,
            "unit": "iter/sec",
            "range": "stddev: 0.00003599455739736256",
            "extra": "mean: 518.0756183734596 usec\nrounds: 283"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.77684224463597,
            "unit": "iter/sec",
            "range": "stddev: 0.0001558322431033322",
            "extra": "mean: 45.92033999999785 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 17.326733388066064,
            "unit": "iter/sec",
            "range": "stddev: 0.0027106490877127644",
            "extra": "mean: 57.71428333333498 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 1.9761976479058105,
            "unit": "iter/sec",
            "range": "stddev: 0.03909829742946004",
            "extra": "mean: 506.0222600000088 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.387930740667508,
            "unit": "iter/sec",
            "range": "stddev: 0.012996627464739988",
            "extra": "mean: 295.16541999998935 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 78.73852199375703,
            "unit": "iter/sec",
            "range": "stddev: 0.0013079323510751244",
            "extra": "mean: 12.700263793106089 msec\nrounds: 58"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1717161775337477,
            "unit": "iter/sec",
            "range": "stddev: 0.0736481936100838",
            "extra": "mean: 853.4490000000005 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.4578813840297646,
            "unit": "iter/sec",
            "range": "stddev: 0.06753123950188927",
            "extra": "mean: 685.9268600000064 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.5948010014735773,
            "unit": "iter/sec",
            "range": "stddev: 0.016108560339387755",
            "extra": "mean: 1.6812345600000185 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 32.79211764939018,
            "unit": "iter/sec",
            "range": "stddev: 0.0005764542855347436",
            "extra": "mean: 30.49513333331788 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.678347368969098,
            "unit": "iter/sec",
            "range": "stddev: 0.001790157926928488",
            "extra": "mean: 78.87463333332789 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.7796939649601353,
            "unit": "iter/sec",
            "range": "stddev: 0.0022443270178879645",
            "extra": "mean: 359.75183333332933 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.694994143315229,
            "unit": "iter/sec",
            "range": "stddev: 0.002396047865208563",
            "extra": "mean: 149.36532857141825 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 39.67511095718677,
            "unit": "iter/sec",
            "range": "stddev: 0.0008284502134348375",
            "extra": "mean: 25.20471842105484 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 21.427587290100693,
            "unit": "iter/sec",
            "range": "stddev: 0.0078437629249665",
            "extra": "mean: 46.66880999999421 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 28.176469422308955,
            "unit": "iter/sec",
            "range": "stddev: 0.001173831570095079",
            "extra": "mean: 35.49060689655609 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 24.637823987383936,
            "unit": "iter/sec",
            "range": "stddev: 0.0011527842498385112",
            "extra": "mean: 40.58800000000247 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 166.34986678777406,
            "unit": "iter/sec",
            "range": "stddev: 0.0003521917019760816",
            "extra": "mean: 6.0114265151518325 msec\nrounds: 132"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 143.4490194885246,
            "unit": "iter/sec",
            "range": "stddev: 0.0003051821975155032",
            "extra": "mean: 6.9711177083367675 msec\nrounds: 96"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 267.4804701968847,
            "unit": "iter/sec",
            "range": "stddev: 0.00013255085882072742",
            "extra": "mean: 3.7385907063193384 msec\nrounds: 269"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 260.59975005586637,
            "unit": "iter/sec",
            "range": "stddev: 0.00014638824858750364",
            "extra": "mean: 3.837302222222484 msec\nrounds: 180"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2113.533115117144,
            "unit": "iter/sec",
            "range": "stddev: 0.00004128752996407208",
            "extra": "mean: 473.14139194103626 usec\nrounds: 819"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.46845399464793,
            "unit": "iter/sec",
            "range": "stddev: 0.002432094471676039",
            "extra": "mean: 74.24757142856768 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.9242235853568745,
            "unit": "iter/sec",
            "range": "stddev: 0.0017242795608745465",
            "extra": "mean: 203.07769999999437 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.4846550190677688,
            "unit": "iter/sec",
            "range": "stddev: 0.02471463704259251",
            "extra": "mean: 402.47035999999525 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 10.37654187630086,
            "unit": "iter/sec",
            "range": "stddev: 0.016596872759554782",
            "extra": "mean: 96.37121999998044 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 141.127325072667,
            "unit": "iter/sec",
            "range": "stddev: 0.00012361869486090984",
            "extra": "mean: 7.085800000000681 msec\nrounds: 129"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 143.27758083126412,
            "unit": "iter/sec",
            "range": "stddev: 0.00022114961812287035",
            "extra": "mean: 6.979458992804222 msec\nrounds: 139"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 132.97214552686054,
            "unit": "iter/sec",
            "range": "stddev: 0.000398078502269014",
            "extra": "mean: 7.520371999999043 msec\nrounds: 125"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 44.35245416914181,
            "unit": "iter/sec",
            "range": "stddev: 0.0006165002737524226",
            "extra": "mean: 22.546666666661014 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 31.100797685298136,
            "unit": "iter/sec",
            "range": "stddev: 0.0003801066342501459",
            "extra": "mean: 32.15351612903218 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 156.02588209342122,
            "unit": "iter/sec",
            "range": "stddev: 0.0003293622627017115",
            "extra": "mean: 6.409193055555009 msec\nrounds: 72"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.596112115984305,
            "unit": "iter/sec",
            "range": "stddev: 0.00028532529603197444",
            "extra": "mean: 104.20886999999652 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.188398533343509,
            "unit": "iter/sec",
            "range": "stddev: 0.0016855116398467238",
            "extra": "mean: 192.73769999999976 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 43.019125227600746,
            "unit": "iter/sec",
            "range": "stddev: 0.0015300356737168587",
            "extra": "mean: 23.24547499999855 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.705181856810395,
            "unit": "iter/sec",
            "range": "stddev: 0.005725181763655908",
            "extra": "mean: 1.418073920000006 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 24.747547790235192,
            "unit": "iter/sec",
            "range": "stddev: 0.0005125970859911764",
            "extra": "mean: 40.408044000002974 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 118.52016749478136,
            "unit": "iter/sec",
            "range": "stddev: 0.0001536366437111444",
            "extra": "mean: 8.43738260869427 msec\nrounds: 115"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 247.239705480639,
            "unit": "iter/sec",
            "range": "stddev: 0.00033079872434535354",
            "extra": "mean: 4.044657786887344 msec\nrounds: 244"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4",
          "message": "refactor(ugrid)!: give MeshDataset the raster bounding-box surface and make it a SpatialObject (#1867)\n\nMeasuring it found a larger consequence than the issue recorded.\n`pyramids.base.protocols.SpatialObject` is the contract Dataset and\nFeatureCollection both satisfy so callers can write utilities taking either,\nand its members are exactly epsg, plot, read_file, top_left_corner and\ntotal_bounds. MeshDataset carried two of the five, so\n`isinstance(mesh, SpatialObject)` was False while NetCDFBase was True.\n\nThe mesh now follows the shape Dataset already settled on -- one private box\nhelper, with total_bounds, top_left_corner and bounds all derived from it so\nthe three cannot drift:\n\n- total_bounds returns the canonical `[minx, miny, maxx, maxy]` ndarray\n- top_left_corner returns the NW corner `[minx, maxy]`\n- plot is a flat facade over glyph.plot, as Dataset keeps one over its own\n  engine, because a runtime_checkable protocol resolves attributes on the\n  object itself\n- bounds returns a one-row GeoDataFrame whose polygon carries the mesh CRS\n- time_values is renamed time_stamp, the old name kept as a deprecated alias\n\nEvery consumer was enumerated and migrated rather than left to break, several\noutside the ugrid tree: cli_ugrid.py built `pyramids mesh info --json` with\n`[float(v) for v in bounds]`, and iterating a GeoDataFrame yields column\nnames, so that raised ValueError on every invocation; four example notebooks\nthe nbval CI step executes on every matrix leg; tests under tests/netcdf/ugrid,\ntests/cli and tests/netcdf/samples; engines/glyph.py, engines/selection.py and\nthe summary line. Mesh2d.bounds and raster Dataset.bounds receivers are\ndeliberately untouched -- several notebooks and tests bind `mesh = ds.mesh`,\na Mesh2d, whose tuple is unchanged.\n\nThe parity guard gains the sweep #1855 asked for by name: it compared\nparameter names, and a property has none, so a shared name could return\nincompatible types with nothing failing. PROPERTY_RETURN_DIVERGENCE records\nthe thirteen shared properties that legitimately differ -- ten parallel engine\nand metadata types, three real and belonging to the other class -- and the\nsweep fails if MeshDataset.bounds is annotated back to tuple. The rename also\nturned a naming divergence into a semantic one, since the two classes'\ntime_stamp return different element types; that is pinned rather than aligned,\nbecause #1381 made the mesh's decoded objects deliberate.\n\nDocs carry both breaks: a docs/migration.md entry under netcdf -> unreleased\nwith before/after snippets, and the UGRID reference pages, whose decoded-dates\nadmonition was written entirely around the old name.\n\nBREAKING CHANGE: MeshDataset.bounds now returns a geopandas.GeoDataFrame with\na single polygon instead of an (xmin, ymin, xmax, ymax) tuple, matching\nDataset.bounds and the geopandas convention. Callers wanting the four numbers\nshould use MeshDataset.total_bounds, which returns them as a NumPy array and\nis the SpatialObject member. Mesh2d.bounds is unchanged. Separately,\nMeshDataset.time_values is deprecated in favour of MeshDataset.time_stamp,\nwhich matches NetCDFBase.time_stamp; the old name still returns the same value\nbut emits a DeprecationWarning. Note that NetCDFBase.get_time_values is\nunrelated -- it returns the raw, undecoded offsets, which is why the mesh's\nuse of that word for the parsed stamps was the collision this removes.\n\nCloses #1855",
          "timestamp": "2026-12-21T14:55:21Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4"
        },
        "date": 1797876326856,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2458.51660271033,
            "unit": "iter/sec",
            "range": "stddev: 0.00025831908617278925",
            "extra": "mean: 406.7493377500787 usec\nrounds: 302"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 18.550790022495697,
            "unit": "iter/sec",
            "range": "stddev: 0.0023130350371092165",
            "extra": "mean: 53.90605999999707 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 12.971060267438096,
            "unit": "iter/sec",
            "range": "stddev: 0.002045798462134695",
            "extra": "mean: 77.0946999999954 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.431728847837616,
            "unit": "iter/sec",
            "range": "stddev: 0.02702134897027109",
            "extra": "mean: 411.2300600000026 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.548326935463463,
            "unit": "iter/sec",
            "range": "stddev: 0.01536943102435323",
            "extra": "mean: 281.82295999998814 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 97.40263865155426,
            "unit": "iter/sec",
            "range": "stddev: 0.0006280156721288884",
            "extra": "mean: 10.266662318845126 msec\nrounds: 69"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.963554157120943,
            "unit": "iter/sec",
            "range": "stddev: 0.06741302237957024",
            "extra": "mean: 509.28058000001784 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.123409141870989,
            "unit": "iter/sec",
            "range": "stddev: 0.06254024365687749",
            "extra": "mean: 470.9407999999826 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.9816837446915514,
            "unit": "iter/sec",
            "range": "stddev: 0.01062502028701605",
            "extra": "mean: 1.0186579999999936 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 35.39718592375152,
            "unit": "iter/sec",
            "range": "stddev: 0.0010766078688833555",
            "extra": "mean: 28.25083333330743 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 15.838063194922077,
            "unit": "iter/sec",
            "range": "stddev: 0.0022638387781381687",
            "extra": "mean: 63.13903333335702 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.4095585610436574,
            "unit": "iter/sec",
            "range": "stddev: 0.005758377129040042",
            "extra": "mean: 293.29309999999015 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.462981794519246,
            "unit": "iter/sec",
            "range": "stddev: 0.02514953103339833",
            "extra": "mean: 154.72734285713483 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 32.5538130281227,
            "unit": "iter/sec",
            "range": "stddev: 0.010424903124490435",
            "extra": "mean: 30.718367741932923 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 22.822534971034738,
            "unit": "iter/sec",
            "range": "stddev: 0.0011606216482422517",
            "extra": "mean: 43.81634210525482 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 35.972509602609584,
            "unit": "iter/sec",
            "range": "stddev: 0.0016258270564880359",
            "extra": "mean: 27.79900571428178 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 31.46162551796975,
            "unit": "iter/sec",
            "range": "stddev: 0.0027498592932900454",
            "extra": "mean: 31.784753125004173 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 153.61637786213822,
            "unit": "iter/sec",
            "range": "stddev: 0.000309977368338448",
            "extra": "mean: 6.50972255638941 msec\nrounds: 133"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 66.34889302505592,
            "unit": "iter/sec",
            "range": "stddev: 0.000999738051543337",
            "extra": "mean: 15.071841509433492 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 165.6208542722982,
            "unit": "iter/sec",
            "range": "stddev: 0.0002590537863720554",
            "extra": "mean: 6.037886982251004 msec\nrounds: 169"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 256.38815639455004,
            "unit": "iter/sec",
            "range": "stddev: 0.00023074024835947231",
            "extra": "mean: 3.900336170213426 msec\nrounds: 188"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1705.5559904535412,
            "unit": "iter/sec",
            "range": "stddev: 0.000050186590416581325",
            "extra": "mean: 586.3190687361017 usec\nrounds: 451"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 11.696364711365774,
            "unit": "iter/sec",
            "range": "stddev: 0.003058533448769383",
            "extra": "mean: 85.4966500000008 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.630070343732697,
            "unit": "iter/sec",
            "range": "stddev: 0.004546217458818774",
            "extra": "mean: 215.97944000000098 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.3023948866939548,
            "unit": "iter/sec",
            "range": "stddev: 0.017504802766625034",
            "extra": "mean: 434.33036000002403 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 15.066181970853373,
            "unit": "iter/sec",
            "range": "stddev: 0.03442529908263085",
            "extra": "mean: 66.37381666666266 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 195.65153322686834,
            "unit": "iter/sec",
            "range": "stddev: 0.000307447378519591",
            "extra": "mean: 5.11112784810353 msec\nrounds: 158"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 198.6742244091191,
            "unit": "iter/sec",
            "range": "stddev: 0.00038345771517728927",
            "extra": "mean: 5.033365566037163 msec\nrounds: 212"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 206.15118486543128,
            "unit": "iter/sec",
            "range": "stddev: 0.00033196148499297387",
            "extra": "mean: 4.850808888887868 msec\nrounds: 180"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 73.14149929659685,
            "unit": "iter/sec",
            "range": "stddev: 0.0006967282414420642",
            "extra": "mean: 13.672128813560272 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 31.26403950774258,
            "unit": "iter/sec",
            "range": "stddev: 0.0006107755714951259",
            "extra": "mean: 31.985629999998842 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 172.35081134705413,
            "unit": "iter/sec",
            "range": "stddev: 0.0004247428919004028",
            "extra": "mean: 5.802119480519012 msec\nrounds: 77"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.811759432927582,
            "unit": "iter/sec",
            "range": "stddev: 0.0021073563500859935",
            "extra": "mean: 101.91851999999813 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.173012257107777,
            "unit": "iter/sec",
            "range": "stddev: 0.004374098043566885",
            "extra": "mean: 193.3109666666629 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 42.19020313950123,
            "unit": "iter/sec",
            "range": "stddev: 0.001166545181420368",
            "extra": "mean: 23.702184999999076 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8272172474663723,
            "unit": "iter/sec",
            "range": "stddev: 0.010627881721995788",
            "extra": "mean: 1.2088722800000027 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 30.722406670442858,
            "unit": "iter/sec",
            "range": "stddev: 0.001801534603557408",
            "extra": "mean: 32.549533333339774 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 125.11926826682802,
            "unit": "iter/sec",
            "range": "stddev: 0.0006935954845390313",
            "extra": "mean: 7.992374107139202 msec\nrounds: 112"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 293.52946845503374,
            "unit": "iter/sec",
            "range": "stddev: 0.0003306267076800306",
            "extra": "mean: 3.4068129692852005 msec\nrounds: 293"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "175389f4d3a5f9afc70b13e8cb300c045348cd23",
          "message": "feat(netcdf): expose 2-D curvilinear coordinates publicly (#1878)\n\nAdd `curvilinear_coords()`, which returns the 2-D `(lon, lat)` arrays\nof a curvilinear variable, cell for cell with `read_array()`. It returns\n`None` on a regular grid and raises `ValueError` on a container. `lon`\nand `lat` stay 1-D, so existing callers are unaffected.\n\nThe arrays are the pair `crop` and `plot` already resolve, so a\ndownstream package no longer needs private helpers to drape a\ncurvilinear field.\n\nFixes in the shared coordinate handling:\n\n- Unpack 2-D coordinates stored as scaled integers. They were read as\n  stored counts, so a crop box never overlapped the grid and plots were\n  drawn on the counts. Fill values in packed coordinates become `NaN`.\n- Draw a cell with a missing coordinate as a blank instead of failing\n  the whole plot. Gaps are filled before the longitude is unwrapped, so\n  a gap beside the 0/360 seam does not shift the rest of its row.\n- Attribute the deprecation warning for model-specific coordinate names\n  to the caller's line instead of a fixed stack depth.\n\nCloses #1857",
          "timestamp": "2026-12-22T17:14:26Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/175389f4d3a5f9afc70b13e8cb300c045348cd23"
        },
        "date": 1797977076275,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2061.0057708148206,
            "unit": "iter/sec",
            "range": "stddev: 0.00010884499682316616",
            "extra": "mean: 485.20000000031496 usec\nrounds: 283"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 16.612068335406168,
            "unit": "iter/sec",
            "range": "stddev: 0.0003483846222089744",
            "extra": "mean: 60.197199999993245 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 11.33435594411435,
            "unit": "iter/sec",
            "range": "stddev: 0.00220490680666562",
            "extra": "mean: 88.22733333333115 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.0395386596183696,
            "unit": "iter/sec",
            "range": "stddev: 0.03959424135959757",
            "extra": "mean: 490.3069600000208 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.1659822551762318,
            "unit": "iter/sec",
            "range": "stddev: 0.01555529925196841",
            "extra": "mean: 315.85773999997855 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 79.60732360839212,
            "unit": "iter/sec",
            "range": "stddev: 0.0005057632367268843",
            "extra": "mean: 12.561658333336823 msec\nrounds: 60"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.727907987932013,
            "unit": "iter/sec",
            "range": "stddev: 0.08159848355988893",
            "extra": "mean: 578.7345200000004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.9227394083592937,
            "unit": "iter/sec",
            "range": "stddev: 0.07606850463100863",
            "extra": "mean: 520.0912799999855 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.8728433437525279,
            "unit": "iter/sec",
            "range": "stddev: 0.0106831572361904",
            "extra": "mean: 1.1456809599999929 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 30.040855563558917,
            "unit": "iter/sec",
            "range": "stddev: 0.0010836857524427522",
            "extra": "mean: 33.288000000008346 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.189384021668635,
            "unit": "iter/sec",
            "range": "stddev: 0.00256809063506058",
            "extra": "mean: 82.0385999999947 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.804461449452316,
            "unit": "iter/sec",
            "range": "stddev: 0.0032963542330946686",
            "extra": "mean: 356.5746999999912 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 5.767409598738442,
            "unit": "iter/sec",
            "range": "stddev: 0.004567695941577501",
            "extra": "mean: 173.38806666666073 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 27.409127636457097,
            "unit": "iter/sec",
            "range": "stddev: 0.010244028154507282",
            "extra": "mean: 36.48419655173162 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 17.054111444979025,
            "unit": "iter/sec",
            "range": "stddev: 0.0013430715739167994",
            "extra": "mean: 58.63688666667031 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 29.411117422673264,
            "unit": "iter/sec",
            "range": "stddev: 0.002413229069794932",
            "extra": "mean: 34.00074827585748 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 26.267910701939133,
            "unit": "iter/sec",
            "range": "stddev: 0.002121035448358437",
            "extra": "mean: 38.06926296297248 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 118.44116251265982,
            "unit": "iter/sec",
            "range": "stddev: 0.0009971952718410009",
            "extra": "mean: 8.4430106796116 msec\nrounds: 103"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 70.04486023072025,
            "unit": "iter/sec",
            "range": "stddev: 0.001466356594873899",
            "extra": "mean: 14.276565000002961 msec\nrounds: 60"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 142.41040416076228,
            "unit": "iter/sec",
            "range": "stddev: 0.0007077981246773341",
            "extra": "mean: 7.021958865246488 msec\nrounds: 141"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 223.9316840414847,
            "unit": "iter/sec",
            "range": "stddev: 0.00024392164030651514",
            "extra": "mean: 4.465647656250127 msec\nrounds: 128"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1624.9784641405367,
            "unit": "iter/sec",
            "range": "stddev: 0.00004852664837741025",
            "extra": "mean: 615.3927710844509 usec\nrounds: 581"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 10.894353100245752,
            "unit": "iter/sec",
            "range": "stddev: 0.0013060654050143887",
            "extra": "mean: 91.79067272727211 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 3.968425303441913,
            "unit": "iter/sec",
            "range": "stddev: 0.004732855821491711",
            "extra": "mean: 251.98911999998475 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.0435218660722803,
            "unit": "iter/sec",
            "range": "stddev: 0.026454277512015182",
            "extra": "mean: 489.35125999998945 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 15.26749607339333,
            "unit": "iter/sec",
            "range": "stddev: 0.0009639477797088397",
            "extra": "mean: 65.49862499998937 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 150.05055549486235,
            "unit": "iter/sec",
            "range": "stddev: 0.00786010593779268",
            "extra": "mean: 6.664420512820024 msec\nrounds: 117"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 174.01742675115605,
            "unit": "iter/sec",
            "range": "stddev: 0.00024861688673898037",
            "extra": "mean: 5.746550898203974 msec\nrounds: 167"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 164.66230334439152,
            "unit": "iter/sec",
            "range": "stddev: 0.0005086767612934111",
            "extra": "mean: 6.073035416664239 msec\nrounds: 144"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 59.45088366161218,
            "unit": "iter/sec",
            "range": "stddev: 0.001074896551081345",
            "extra": "mean: 16.820607843138024 msec\nrounds: 51"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 25.686351544875595,
            "unit": "iter/sec",
            "range": "stddev: 0.0008022512141602353",
            "extra": "mean: 38.9311809523801 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 126.37493294219418,
            "unit": "iter/sec",
            "range": "stddev: 0.0008481475277575208",
            "extra": "mean: 7.912961666673369 msec\nrounds: 60"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 8.484058924616829,
            "unit": "iter/sec",
            "range": "stddev: 0.0031486205878273207",
            "extra": "mean: 117.86811111111699 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.628020107081172,
            "unit": "iter/sec",
            "range": "stddev: 0.0044336044554010075",
            "extra": "mean: 216.07512000000497 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 32.75381251895936,
            "unit": "iter/sec",
            "range": "stddev: 0.0015479386029202094",
            "extra": "mean: 30.530796969701026 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6879641565170715,
            "unit": "iter/sec",
            "range": "stddev: 0.07758399285446883",
            "extra": "mean: 1.4535641000000055 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 25.950792108006894,
            "unit": "iter/sec",
            "range": "stddev: 0.0013156061093724956",
            "extra": "mean: 38.53446923076612 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 113.51549066019032,
            "unit": "iter/sec",
            "range": "stddev: 0.000494462146431643",
            "extra": "mean: 8.80937037037094 msec\nrounds: 108"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 253.62299394469716,
            "unit": "iter/sec",
            "range": "stddev: 0.0004646722544695802",
            "extra": "mean: 3.942860165975532 msec\nrounds: 241"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797981628807,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1885.418297407817,
            "unit": "iter/sec",
            "range": "stddev: 0.000042917037758921",
            "extra": "mean: 530.3862815879418 usec\nrounds: 277"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.791942734261326,
            "unit": "iter/sec",
            "range": "stddev: 0.0005070441864369929",
            "extra": "mean: 45.888519999999744 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 17.35124225737096,
            "unit": "iter/sec",
            "range": "stddev: 0.0007652922164969203",
            "extra": "mean: 57.63276111110668 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.2442452502232646,
            "unit": "iter/sec",
            "range": "stddev: 0.004927802982577358",
            "extra": "mean: 445.5840999999964 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.3385686541255306,
            "unit": "iter/sec",
            "range": "stddev: 0.01519319908538331",
            "extra": "mean: 299.5295599999963 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 70.01314496797983,
            "unit": "iter/sec",
            "range": "stddev: 0.001189608947680963",
            "extra": "mean: 14.283032142854678 msec\nrounds: 56"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1647185777854339,
            "unit": "iter/sec",
            "range": "stddev: 0.07274161089868485",
            "extra": "mean: 858.5765000000038 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.4424645464572663,
            "unit": "iter/sec",
            "range": "stddev: 0.07868411572581581",
            "extra": "mean: 693.2579400000009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.6024775660851033,
            "unit": "iter/sec",
            "range": "stddev: 0.011254973617157214",
            "extra": "mean: 1.659812839999995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 31.586627906372048,
            "unit": "iter/sec",
            "range": "stddev: 0.000531396277126659",
            "extra": "mean: 31.658966666659204 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.896453088507835,
            "unit": "iter/sec",
            "range": "stddev: 0.002928007194331168",
            "extra": "mean: 77.5406999999954 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.736043737300863,
            "unit": "iter/sec",
            "range": "stddev: 0.01237239958549777",
            "extra": "mean: 365.4912333333205 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.539993226435104,
            "unit": "iter/sec",
            "range": "stddev: 0.009865304228776467",
            "extra": "mean: 152.90535714286844 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 39.11338942258785,
            "unit": "iter/sec",
            "range": "stddev: 0.005921749986210222",
            "extra": "mean: 25.566692499998567 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 22.53316140135994,
            "unit": "iter/sec",
            "range": "stddev: 0.0007546815142952491",
            "extra": "mean: 44.37903684210273 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 29.02373561098246,
            "unit": "iter/sec",
            "range": "stddev: 0.0011143202445991606",
            "extra": "mean: 34.4545586206899 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 25.121163941177784,
            "unit": "iter/sec",
            "range": "stddev: 0.0005646407245241054",
            "extra": "mean: 39.80707272726456 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 163.96315209778078,
            "unit": "iter/sec",
            "range": "stddev: 0.0004888644419796953",
            "extra": "mean: 6.098931297707924 msec\nrounds: 131"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 85.92410323960374,
            "unit": "iter/sec",
            "range": "stddev: 0.0006932424263845195",
            "extra": "mean: 11.638177906977383 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 263.6612033908336,
            "unit": "iter/sec",
            "range": "stddev: 0.0001383848819564999",
            "extra": "mean: 3.792746096655212 msec\nrounds: 269"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 241.6068060634933,
            "unit": "iter/sec",
            "range": "stddev: 0.00020227937548829256",
            "extra": "mean: 4.138956250004 msec\nrounds: 160"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2259.832582647544,
            "unit": "iter/sec",
            "range": "stddev: 0.000034329395839353926",
            "extra": "mean: 442.51065662060404 usec\nrounds: 929"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 12.89627291264889,
            "unit": "iter/sec",
            "range": "stddev: 0.0028302316695497766",
            "extra": "mean: 77.54178333332125 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.89369236331484,
            "unit": "iter/sec",
            "range": "stddev: 0.0005480812412444427",
            "extra": "mean: 204.34467999999697 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.5357287991391577,
            "unit": "iter/sec",
            "range": "stddev: 0.007594216713929234",
            "extra": "mean: 394.3639400000052 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 10.703446563309804,
            "unit": "iter/sec",
            "range": "stddev: 0.01791243917292992",
            "extra": "mean: 93.42785000000713 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 136.42629228492603,
            "unit": "iter/sec",
            "range": "stddev: 0.00022733005261416116",
            "extra": "mean: 7.329965384615907 msec\nrounds: 130"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 139.35655768853164,
            "unit": "iter/sec",
            "range": "stddev: 0.0001845231548544691",
            "extra": "mean: 7.175837410070406 msec\nrounds: 139"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 128.25718472697582,
            "unit": "iter/sec",
            "range": "stddev: 0.00037993192147786506",
            "extra": "mean: 7.796834166668513 msec\nrounds: 120"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 44.31579984394874,
            "unit": "iter/sec",
            "range": "stddev: 0.00024947400512331927",
            "extra": "mean: 22.56531538461104 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 31.30426177229457,
            "unit": "iter/sec",
            "range": "stddev: 0.0005406938865264254",
            "extra": "mean: 31.944532258065802 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 152.54595984173324,
            "unit": "iter/sec",
            "range": "stddev: 0.00027062425426486737",
            "extra": "mean: 6.555401408450949 msec\nrounds: 71"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.589096660109023,
            "unit": "iter/sec",
            "range": "stddev: 0.0005669526542113662",
            "extra": "mean: 104.28510999998934 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.174868286664914,
            "unit": "iter/sec",
            "range": "stddev: 0.0011855725109204097",
            "extra": "mean: 193.24163333333408 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 42.35342993957296,
            "unit": "iter/sec",
            "range": "stddev: 0.0007159534086515965",
            "extra": "mean: 23.6108386363686 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6853155558092174,
            "unit": "iter/sec",
            "range": "stddev: 0.042697438514123075",
            "extra": "mean: 1.459181819999992 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 24.629615578121484,
            "unit": "iter/sec",
            "range": "stddev: 0.002284109827574222",
            "extra": "mean: 40.601526923071475 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 114.95470629227337,
            "unit": "iter/sec",
            "range": "stddev: 0.0004960582506854362",
            "extra": "mean: 8.699078378378795 msec\nrounds: 111"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 249.03593147168732,
            "unit": "iter/sec",
            "range": "stddev: 0.0002573727069363198",
            "extra": "mean: 4.015484810125438 msec\nrounds: 237"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797984205687,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 3360.215053773003,
            "unit": "iter/sec",
            "range": "stddev: 0.00005135410554733794",
            "extra": "mean: 297.59999999915317 usec\nrounds: 333"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 18.270045894353068,
            "unit": "iter/sec",
            "range": "stddev: 0.0012654069839443034",
            "extra": "mean: 54.734400000006644 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 12.233531337742846,
            "unit": "iter/sec",
            "range": "stddev: 0.0018013625965754888",
            "extra": "mean: 81.74254615384878 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.851937012803626,
            "unit": "iter/sec",
            "range": "stddev: 0.029384021588980173",
            "extra": "mean: 350.6388799999968 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.092709027132787,
            "unit": "iter/sec",
            "range": "stddev: 0.013081329649088492",
            "extra": "mean: 244.33693999999946 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 122.73699915821754,
            "unit": "iter/sec",
            "range": "stddev: 0.0006222020498700648",
            "extra": "mean: 8.147502439023478 msec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.439326390750212,
            "unit": "iter/sec",
            "range": "stddev: 0.06134996873678238",
            "extra": "mean: 409.9492400000031 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.902047313122072,
            "unit": "iter/sec",
            "range": "stddev: 0.004496069773927231",
            "extra": "mean: 344.5843200000013 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.176374955871232,
            "unit": "iter/sec",
            "range": "stddev: 0.061698144712020314",
            "extra": "mean: 850.0691000000018 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 44.00091521906226,
            "unit": "iter/sec",
            "range": "stddev: 0.0011931303533176155",
            "extra": "mean: 22.726799999986724 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 17.884533872413897,
            "unit": "iter/sec",
            "range": "stddev: 0.001486398756498942",
            "extra": "mean: 55.91423333333031 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.7276777338104248,
            "unit": "iter/sec",
            "range": "stddev: 0.014056633990514628",
            "extra": "mean: 268.2635333333394 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 7.663568002287417,
            "unit": "iter/sec",
            "range": "stddev: 0.021880488658147366",
            "extra": "mean: 130.48752222222345 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 30.066611638506068,
            "unit": "iter/sec",
            "range": "stddev: 0.007505098652896559",
            "extra": "mean: 33.25948437499715 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 23.61061282880201,
            "unit": "iter/sec",
            "range": "stddev: 0.0008810505985125383",
            "extra": "mean: 42.35383500000154 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 40.89043857826926,
            "unit": "iter/sec",
            "range": "stddev: 0.0008380066979189437",
            "extra": "mean: 24.455594871790836 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 36.974458044385,
            "unit": "iter/sec",
            "range": "stddev: 0.0004917874035313967",
            "extra": "mean: 27.04569729729579 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 163.11928205443868,
            "unit": "iter/sec",
            "range": "stddev: 0.00020637209169380963",
            "extra": "mean: 6.130483088236402 msec\nrounds: 136"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 71.71423568251979,
            "unit": "iter/sec",
            "range": "stddev: 0.000826571998619225",
            "extra": "mean: 13.94423283582102 msec\nrounds: 67"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 168.39204730286346,
            "unit": "iter/sec",
            "range": "stddev: 0.00014123678130988182",
            "extra": "mean: 5.938522727272496 msec\nrounds: 176"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 292.2118877583289,
            "unit": "iter/sec",
            "range": "stddev: 0.00008032468459903675",
            "extra": "mean: 3.422174257424601 msec\nrounds: 202"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1755.4073463575965,
            "unit": "iter/sec",
            "range": "stddev: 0.00003762282265502345",
            "extra": "mean: 569.6683462530574 usec\nrounds: 774"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 14.934857140127072,
            "unit": "iter/sec",
            "range": "stddev: 0.0010825964291366688",
            "extra": "mean: 66.95745333332943 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.626490492496763,
            "unit": "iter/sec",
            "range": "stddev: 0.0016593166658789029",
            "extra": "mean: 177.73068333334172 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.476824967980858,
            "unit": "iter/sec",
            "range": "stddev: 0.05617590411422714",
            "extra": "mean: 403.74269999999797 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 19.491299362411,
            "unit": "iter/sec",
            "range": "stddev: 0.008717508240175162",
            "extra": "mean: 51.30494285714484 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 222.25839967758793,
            "unit": "iter/sec",
            "range": "stddev: 0.00027067712335162767",
            "extra": "mean: 4.499267525774585 msec\nrounds: 194"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 224.0106600169613,
            "unit": "iter/sec",
            "range": "stddev: 0.0002451110549992359",
            "extra": "mean: 4.464073271889308 msec\nrounds: 217"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 228.19139435175964,
            "unit": "iter/sec",
            "range": "stddev: 0.00027250014696898956",
            "extra": "mean: 4.382286206895641 msec\nrounds: 174"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 85.21035240622203,
            "unit": "iter/sec",
            "range": "stddev: 0.0003877641881910456",
            "extra": "mean: 11.735663235292293 msec\nrounds: 68"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 25.41633421774908,
            "unit": "iter/sec",
            "range": "stddev: 0.0007019215080261238",
            "extra": "mean: 39.34477692308856 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 204.08946699112025,
            "unit": "iter/sec",
            "range": "stddev: 0.00020827755485515722",
            "extra": "mean: 4.899811904763851 msec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 10.332611459522454,
            "unit": "iter/sec",
            "range": "stddev: 0.0030191124309685824",
            "extra": "mean: 96.78095454546565 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.96321107671527,
            "unit": "iter/sec",
            "range": "stddev: 0.008845264126889857",
            "extra": "mean: 167.69488571429747 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 37.486805425467054,
            "unit": "iter/sec",
            "range": "stddev: 0.0008295220215724394",
            "extra": "mean: 26.676052777776565 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.948634496611556,
            "unit": "iter/sec",
            "range": "stddev: 0.09360885204122533",
            "extra": "mean: 1.0541467800000077 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 38.63729906570717,
            "unit": "iter/sec",
            "range": "stddev: 0.0008795537500917884",
            "extra": "mean: 25.881726315790992 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 163.2650606110573,
            "unit": "iter/sec",
            "range": "stddev: 0.0003729416429594815",
            "extra": "mean: 6.125009210527154 msec\nrounds: 152"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 360.3889617652403,
            "unit": "iter/sec",
            "range": "stddev: 0.00021119587829822962",
            "extra": "mean: 2.7747797687860554 msec\nrounds: 346"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797986089753,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1938.893499718948,
            "unit": "iter/sec",
            "range": "stddev: 0.00003865809021826885",
            "extra": "mean: 515.7580858076809 usec\nrounds: 303"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.97791571117837,
            "unit": "iter/sec",
            "range": "stddev: 0.0008161507287160337",
            "extra": "mean: 45.500219999996716 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 18.453039006714945,
            "unit": "iter/sec",
            "range": "stddev: 0.0011704378246644082",
            "extra": "mean: 54.19161578947003 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.2378703065537864,
            "unit": "iter/sec",
            "range": "stddev: 0.023458425062903108",
            "extra": "mean: 446.8534199999965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.443067806469071,
            "unit": "iter/sec",
            "range": "stddev: 0.024675355203380708",
            "extra": "mean: 290.43865999999525 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 83.76574441056268,
            "unit": "iter/sec",
            "range": "stddev: 0.0011542043820858363",
            "extra": "mean: 11.93805423728679 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1669810280159985,
            "unit": "iter/sec",
            "range": "stddev: 0.07191488520147783",
            "extra": "mean: 856.9119599999965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.4925984431362334,
            "unit": "iter/sec",
            "range": "stddev: 0.06444886250914031",
            "extra": "mean: 669.9725600000022 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.601947154577738,
            "unit": "iter/sec",
            "range": "stddev: 0.006502389735316813",
            "extra": "mean: 1.661275400000011 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 33.54995420429182,
            "unit": "iter/sec",
            "range": "stddev: 0.00029158314423019874",
            "extra": "mean: 29.806300000018382 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.220407549911545,
            "unit": "iter/sec",
            "range": "stddev: 0.0016117449746581893",
            "extra": "mean: 75.64063333332645 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.832367197146929,
            "unit": "iter/sec",
            "range": "stddev: 0.006243416120482563",
            "extra": "mean: 353.06156666667715 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.92787801867431,
            "unit": "iter/sec",
            "range": "stddev: 0.003526639928150476",
            "extra": "mean: 144.34434285714457 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 41.0020322657291,
            "unit": "iter/sec",
            "range": "stddev: 0.0006273613658491403",
            "extra": "mean: 24.389035000000092 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 22.901307046298772,
            "unit": "iter/sec",
            "range": "stddev: 0.005620854945189248",
            "extra": "mean: 43.665629999996725 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 29.900666994178053,
            "unit": "iter/sec",
            "range": "stddev: 0.0013528691707631274",
            "extra": "mean: 33.44407000000065 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 25.818876754547894,
            "unit": "iter/sec",
            "range": "stddev: 0.0012833431153902743",
            "extra": "mean: 38.73135185185211 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 174.77812726972624,
            "unit": "iter/sec",
            "range": "stddev: 0.0003163630718194626",
            "extra": "mean: 5.721539735099408 msec\nrounds: 151"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 115.19005734937944,
            "unit": "iter/sec",
            "range": "stddev: 0.0006853042843647472",
            "extra": "mean: 8.681304819277333 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 280.02204950996577,
            "unit": "iter/sec",
            "range": "stddev: 0.00014042161925604242",
            "extra": "mean: 3.5711473498247175 msec\nrounds: 283"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 258.5936251014497,
            "unit": "iter/sec",
            "range": "stddev: 0.00020089052230008982",
            "extra": "mean: 3.8670713541669364 msec\nrounds: 192"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2258.2058251519065,
            "unit": "iter/sec",
            "range": "stddev: 0.000031450797100015786",
            "extra": "mean: 442.8294307197313 usec\nrounds: 931"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.360267632881932,
            "unit": "iter/sec",
            "range": "stddev: 0.001978315392919413",
            "extra": "mean: 74.84879999999602 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.853638137493809,
            "unit": "iter/sec",
            "range": "stddev: 0.004773891224317716",
            "extra": "mean: 206.03101666667575 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.495287275686744,
            "unit": "iter/sec",
            "range": "stddev: 0.01874499328242837",
            "extra": "mean: 400.75546000000486 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 11.360512222776075,
            "unit": "iter/sec",
            "range": "stddev: 0.0010021285500852557",
            "extra": "mean: 88.02419999999245 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 140.5937631347836,
            "unit": "iter/sec",
            "range": "stddev: 0.00025262518298387586",
            "extra": "mean: 7.112691044775052 msec\nrounds: 134"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 144.04735390551699,
            "unit": "iter/sec",
            "range": "stddev: 0.0002435276725819904",
            "extra": "mean: 6.942161538461278 msec\nrounds: 143"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 141.63924314380483,
            "unit": "iter/sec",
            "range": "stddev: 0.00016081143619331488",
            "extra": "mean: 7.060190225562773 msec\nrounds: 133"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 44.702492063351485,
            "unit": "iter/sec",
            "range": "stddev: 0.0006691329801071009",
            "extra": "mean: 22.37011750000022 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 31.55635862105884,
            "unit": "iter/sec",
            "range": "stddev: 0.0009113085022132286",
            "extra": "mean: 31.689334374995326 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 153.79325572636995,
            "unit": "iter/sec",
            "range": "stddev: 0.0003844215888605812",
            "extra": "mean: 6.502235714283902 msec\nrounds: 70"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.390594549528986,
            "unit": "iter/sec",
            "range": "stddev: 0.005301480516912401",
            "extra": "mean: 106.48953000001029 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.189155529802054,
            "unit": "iter/sec",
            "range": "stddev: 0.0029906798046041207",
            "extra": "mean: 192.7095833333302 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 44.08166569385219,
            "unit": "iter/sec",
            "range": "stddev: 0.000769810901511263",
            "extra": "mean: 22.68516818182449 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6896046933502387,
            "unit": "iter/sec",
            "range": "stddev: 0.006234962135234792",
            "extra": "mean: 1.4501061400000026 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 24.799830646919133,
            "unit": "iter/sec",
            "range": "stddev: 0.002845528539966119",
            "extra": "mean: 40.32285599999568 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 115.9434675925007,
            "unit": "iter/sec",
            "range": "stddev: 0.0010014777831840248",
            "extra": "mean: 8.6248929824545 msec\nrounds: 114"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 248.5965248854851,
            "unit": "iter/sec",
            "range": "stddev: 0.00025639871049104243",
            "extra": "mean: 4.022582377049098 msec\nrounds: 244"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797989191618,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4453.453938652124,
            "unit": "iter/sec",
            "range": "stddev: 0.00017168989194028868",
            "extra": "mean: 224.54481707352264 usec\nrounds: 328"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 33.35152102946765,
            "unit": "iter/sec",
            "range": "stddev: 0.0011027571754556752",
            "extra": "mean: 29.983640000000378 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 24.230558611299468,
            "unit": "iter/sec",
            "range": "stddev: 0.0022304277119667656",
            "extra": "mean: 41.270199999997885 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.9720762734633306,
            "unit": "iter/sec",
            "range": "stddev: 0.037971012520096804",
            "extra": "mean: 336.46512000000257 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.4373183084552,
            "unit": "iter/sec",
            "range": "stddev: 0.06219743272742869",
            "extra": "mean: 225.3613400000006 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 122.66659388451194,
            "unit": "iter/sec",
            "range": "stddev: 0.0007800222295915539",
            "extra": "mean: 8.152178749998384 msec\nrounds: 80"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.8272934240886913,
            "unit": "iter/sec",
            "range": "stddev: 0.08281651607187761",
            "extra": "mean: 353.6951600000009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.922028418362714,
            "unit": "iter/sec",
            "range": "stddev: 0.07702980364610446",
            "extra": "mean: 342.2280199999989 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.3869131155796504,
            "unit": "iter/sec",
            "range": "stddev: 0.008414842939416725",
            "extra": "mean: 721.0257000000013 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 43.81001058740092,
            "unit": "iter/sec",
            "range": "stddev: 0.0000395361016359984",
            "extra": "mean: 22.82583333334287 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 17.60889930292227,
            "unit": "iter/sec",
            "range": "stddev: 0.00173560351559488",
            "extra": "mean: 56.78946666666699 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.1292163944754945,
            "unit": "iter/sec",
            "range": "stddev: 0.009327492069685703",
            "extra": "mean: 242.17670000000643 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 9.121674009614157,
            "unit": "iter/sec",
            "range": "stddev: 0.016106089495104153",
            "extra": "mean: 109.62900000000104 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 56.183994894944455,
            "unit": "iter/sec",
            "range": "stddev: 0.000571320235019547",
            "extra": "mean: 17.798663157894847 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 30.1470129855004,
            "unit": "iter/sec",
            "range": "stddev: 0.008547792424515378",
            "extra": "mean: 33.17078214285983 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 49.561253615280584,
            "unit": "iter/sec",
            "range": "stddev: 0.0007060463956254065",
            "extra": "mean: 20.177052173911978 msec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 43.79305155556527,
            "unit": "iter/sec",
            "range": "stddev: 0.0013068224922369088",
            "extra": "mean: 22.834672727274675 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 220.14915104991323,
            "unit": "iter/sec",
            "range": "stddev: 0.00030860325609105425",
            "extra": "mean: 4.542374999998413 msec\nrounds: 168"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 90.2522829747026,
            "unit": "iter/sec",
            "range": "stddev: 0.0002560776061506158",
            "extra": "mean: 11.080052127659714 msec\nrounds: 94"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 341.35224868481487,
            "unit": "iter/sec",
            "range": "stddev: 0.00009340594045331699",
            "extra": "mean: 2.929525157232354 msec\nrounds: 318"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 458.2246808253383,
            "unit": "iter/sec",
            "range": "stddev: 0.00012538861603736477",
            "extra": "mean: 2.1823355263161184 msec\nrounds: 228"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 3151.3388318725883,
            "unit": "iter/sec",
            "range": "stddev: 0.000029819155225873364",
            "extra": "mean: 317.32544589811056 usec\nrounds: 841"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.251790617211764,
            "unit": "iter/sec",
            "range": "stddev: 0.00030979183595696377",
            "extra": "mean: 61.53168124999908 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.709667641877876,
            "unit": "iter/sec",
            "range": "stddev: 0.0333263709067702",
            "extra": "mean: 175.1415428571436 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.665227771548074,
            "unit": "iter/sec",
            "range": "stddev: 0.02995630227928682",
            "extra": "mean: 272.83434000000284 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.312728538492532,
            "unit": "iter/sec",
            "range": "stddev: 0.0005515554216365913",
            "extra": "mean: 69.86788000000197 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 173.0478992203886,
            "unit": "iter/sec",
            "range": "stddev: 0.0006589950114991183",
            "extra": "mean: 5.7787468354436955 msec\nrounds: 158"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 174.76829334782857,
            "unit": "iter/sec",
            "range": "stddev: 0.00012831596297407209",
            "extra": "mean: 5.721861676647337 msec\nrounds: 167"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 157.70686283866442,
            "unit": "iter/sec",
            "range": "stddev: 0.00025151689403734104",
            "extra": "mean: 6.340878145696228 msec\nrounds: 151"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 56.22749283745684,
            "unit": "iter/sec",
            "range": "stddev: 0.00011038768123044888",
            "extra": "mean: 17.78489400000126 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 43.141861534339704,
            "unit": "iter/sec",
            "range": "stddev: 0.0011641681845960092",
            "extra": "mean: 23.17934285714649 msec\nrounds: 42"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 213.57396662488588,
            "unit": "iter/sec",
            "range": "stddev: 0.00023979853088720136",
            "extra": "mean: 4.682218604650287 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 17.359306198679963,
            "unit": "iter/sec",
            "range": "stddev: 0.001255103481974145",
            "extra": "mean: 57.60598888889016 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.113496477679986,
            "unit": "iter/sec",
            "range": "stddev: 0.006923142010531385",
            "extra": "mean: 109.72736999999029 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 60.36194042562749,
            "unit": "iter/sec",
            "range": "stddev: 0.00039422572925200676",
            "extra": "mean: 16.56673050847511 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0272721230499446,
            "unit": "iter/sec",
            "range": "stddev: 0.0924351726936895",
            "extra": "mean: 973.4518999999977 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 36.05161539007078,
            "unit": "iter/sec",
            "range": "stddev: 0.00037799918678944937",
            "extra": "mean: 27.73800810810316 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 162.19858560810115,
            "unit": "iter/sec",
            "range": "stddev: 0.00028567731584497796",
            "extra": "mean: 6.165281874998385 msec\nrounds: 160"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 392.04635948233,
            "unit": "iter/sec",
            "range": "stddev: 0.00012429821136602175",
            "extra": "mean: 2.55071874999791 msec\nrounds: 336"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797991872417,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4735.534753079002,
            "unit": "iter/sec",
            "range": "stddev: 0.000026428946620469865",
            "extra": "mean: 211.16939313977352 usec\nrounds: 379"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.301668261448338,
            "unit": "iter/sec",
            "range": "stddev: 0.02093128239232302",
            "extra": "mean: 46.94468000000711 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 25.098112705587287,
            "unit": "iter/sec",
            "range": "stddev: 0.0024193445170835",
            "extra": "mean: 39.84363333332957 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0771590240088957,
            "unit": "iter/sec",
            "range": "stddev: 0.06327761319963504",
            "extra": "mean: 324.97507999999584 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.504134100081386,
            "unit": "iter/sec",
            "range": "stddev: 0.0006612183769345921",
            "extra": "mean: 181.68161999999484 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 130.49840603726423,
            "unit": "iter/sec",
            "range": "stddev: 0.014429609294770399",
            "extra": "mean: 7.662928846153468 msec\nrounds: 104"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.968571496085245,
            "unit": "iter/sec",
            "range": "stddev: 0.07043422076472769",
            "extra": "mean: 336.8623599999978 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.411228043460131,
            "unit": "iter/sec",
            "range": "stddev: 0.0030137883142309025",
            "extra": "mean: 293.1495600000005 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.3685703708620531,
            "unit": "iter/sec",
            "range": "stddev: 0.012996928762213132",
            "extra": "mean: 730.689499999994 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 51.916138131543335,
            "unit": "iter/sec",
            "range": "stddev: 0.001240311349335684",
            "extra": "mean: 19.261833333331424 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 21.38496138232322,
            "unit": "iter/sec",
            "range": "stddev: 0.0009910698125449265",
            "extra": "mean: 46.761833333334835 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.857992774545464,
            "unit": "iter/sec",
            "range": "stddev: 0.0016818335361329416",
            "extra": "mean: 205.84633333333122 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.06258028222678,
            "unit": "iter/sec",
            "range": "stddev: 0.05597516856953923",
            "extra": "mean: 124.02977272727546 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 55.67578076155184,
            "unit": "iter/sec",
            "range": "stddev: 0.013255142972893161",
            "extra": "mean: 17.961131147541487 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 37.39683470612046,
            "unit": "iter/sec",
            "range": "stddev: 0.0006141570768735739",
            "extra": "mean: 26.740231034482115 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 55.49496213650279,
            "unit": "iter/sec",
            "range": "stddev: 0.0007630457380677036",
            "extra": "mean: 18.019653703704975 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 50.074778335652,
            "unit": "iter/sec",
            "range": "stddev: 0.00044835413756100874",
            "extra": "mean: 19.9701333333317 msec\nrounds: 51"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 257.6089108904523,
            "unit": "iter/sec",
            "range": "stddev: 0.00014116765263153533",
            "extra": "mean: 3.8818532967023334 msec\nrounds: 182"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 125.26391726506706,
            "unit": "iter/sec",
            "range": "stddev: 0.0007673393199975561",
            "extra": "mean: 7.983144881889101 msec\nrounds: 127"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 352.4543991387839,
            "unit": "iter/sec",
            "range": "stddev: 0.00007761654754910246",
            "extra": "mean: 2.837246470588769 msec\nrounds: 340"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 476.275018233036,
            "unit": "iter/sec",
            "range": "stddev: 0.00010771425289071975",
            "extra": "mean: 2.099627235772235 msec\nrounds: 246"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 3186.7819339568014,
            "unit": "iter/sec",
            "range": "stddev: 0.00002134765806567991",
            "extra": "mean: 313.7961808257055 usec\nrounds: 1283"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 16.98305628779172,
            "unit": "iter/sec",
            "range": "stddev: 0.008986607131419914",
            "extra": "mean: 58.88221666666974 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 6.044253085310478,
            "unit": "iter/sec",
            "range": "stddev: 0.01031129952081398",
            "extra": "mean: 165.4464142857169 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 4.116962916456468,
            "unit": "iter/sec",
            "range": "stddev: 0.0034096792539794326",
            "extra": "mean: 242.89750000000367 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.525491414321154,
            "unit": "iter/sec",
            "range": "stddev: 0.0014944990732065357",
            "extra": "mean: 68.84448666666572 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 194.02440121420423,
            "unit": "iter/sec",
            "range": "stddev: 0.00009032874364705984",
            "extra": "mean: 5.153990909091859 msec\nrounds: 165"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 195.13554114684231,
            "unit": "iter/sec",
            "range": "stddev: 0.00028934340705533156",
            "extra": "mean: 5.124643076924083 msec\nrounds: 195"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 195.34602391628553,
            "unit": "iter/sec",
            "range": "stddev: 0.00010347927611178506",
            "extra": "mean: 5.119121341464029 msec\nrounds: 164"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 59.43839020204475,
            "unit": "iter/sec",
            "range": "stddev: 0.00042897138442720453",
            "extra": "mean: 16.824143396225406 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 46.51379604246808,
            "unit": "iter/sec",
            "range": "stddev: 0.0012337438867091584",
            "extra": "mean: 21.49899782608538 msec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 250.63126099985595,
            "unit": "iter/sec",
            "range": "stddev: 0.00012277787066802446",
            "extra": "mean: 3.9899252631561177 msec\nrounds: 95"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 17.47468306749792,
            "unit": "iter/sec",
            "range": "stddev: 0.0006962297518200079",
            "extra": "mean: 57.22564444444503 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.181352086305708,
            "unit": "iter/sec",
            "range": "stddev: 0.006018729179965722",
            "extra": "mean: 108.91642000000559 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 68.51283786062193,
            "unit": "iter/sec",
            "range": "stddev: 0.0014493716651132712",
            "extra": "mean: 14.595804687500102 msec\nrounds: 64"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0676091007355697,
            "unit": "iter/sec",
            "range": "stddev: 0.0066286656215270795",
            "extra": "mean: 936.6724199999908 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 39.14189431111833,
            "unit": "iter/sec",
            "range": "stddev: 0.0006766510181534397",
            "extra": "mean: 25.548073684209715 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 175.7817198113314,
            "unit": "iter/sec",
            "range": "stddev: 0.0007964398420156386",
            "extra": "mean: 5.688873684210802 msec\nrounds: 171"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 396.3735226440566,
            "unit": "iter/sec",
            "range": "stddev: 0.00008010709210411039",
            "extra": "mean: 2.522872853184999 msec\nrounds: 361"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797992430008,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1925.0513347035153,
            "unit": "iter/sec",
            "range": "stddev: 0.00003260462430095795",
            "extra": "mean: 519.4666666663276 usec\nrounds: 285"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.53760401047347,
            "unit": "iter/sec",
            "range": "stddev: 0.0005158919334584812",
            "extra": "mean: 46.430420000001504 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 17.627202298585566,
            "unit": "iter/sec",
            "range": "stddev: 0.002320133614308473",
            "extra": "mean: 56.7305000000052 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.148687175771133,
            "unit": "iter/sec",
            "range": "stddev: 0.025753501833014888",
            "extra": "mean: 465.40046000000643 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.3621770015392256,
            "unit": "iter/sec",
            "range": "stddev: 0.009939691993097854",
            "extra": "mean: 297.4263400000041 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 74.27893420200246,
            "unit": "iter/sec",
            "range": "stddev: 0.001119933138442284",
            "extra": "mean: 13.462767213117084 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1889431897738352,
            "unit": "iter/sec",
            "range": "stddev: 0.06313432264252476",
            "extra": "mean: 841.0830799999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.454035452932183,
            "unit": "iter/sec",
            "range": "stddev: 0.06358720622816726",
            "extra": "mean: 687.7411400000028 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.5936947503954693,
            "unit": "iter/sec",
            "range": "stddev: 0.005417778860677262",
            "extra": "mean: 1.684367259999999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 34.58891079520661,
            "unit": "iter/sec",
            "range": "stddev: 0.0006944795749061479",
            "extra": "mean: 28.91099999999369 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.663759474106849,
            "unit": "iter/sec",
            "range": "stddev: 0.0013744971407469253",
            "extra": "mean: 73.18630000001274 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.961560134083665,
            "unit": "iter/sec",
            "range": "stddev: 0.004388883894962817",
            "extra": "mean: 337.65986666666475 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.754252598047249,
            "unit": "iter/sec",
            "range": "stddev: 0.0048892026595004495",
            "extra": "mean: 148.0548714285744 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 40.71781020431453,
            "unit": "iter/sec",
            "range": "stddev: 0.001119604188183187",
            "extra": "mean: 24.559277499997734 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 23.49257540646634,
            "unit": "iter/sec",
            "range": "stddev: 0.005975645385052431",
            "extra": "mean: 42.566640000003986 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 29.757878001428814,
            "unit": "iter/sec",
            "range": "stddev: 0.0022691581303379764",
            "extra": "mean: 33.604546666667076 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 25.946152891829904,
            "unit": "iter/sec",
            "range": "stddev: 0.0009739673700253733",
            "extra": "mean: 38.54135925927141 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 175.5436864509694,
            "unit": "iter/sec",
            "range": "stddev: 0.0002637562265046386",
            "extra": "mean: 5.69658767123651 msec\nrounds: 146"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 133.4585537047125,
            "unit": "iter/sec",
            "range": "stddev: 0.0015271971887689986",
            "extra": "mean: 7.492962962962856 msec\nrounds: 108"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 280.50031906904803,
            "unit": "iter/sec",
            "range": "stddev: 0.00007683990182388322",
            "extra": "mean: 3.565058333334158 msec\nrounds: 276"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 263.64075120619316,
            "unit": "iter/sec",
            "range": "stddev: 0.00013620143483802897",
            "extra": "mean: 3.793040322578588 msec\nrounds: 186"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2209.941992146278,
            "unit": "iter/sec",
            "range": "stddev: 0.000032718649283561656",
            "extra": "mean: 452.5005649713041 usec\nrounds: 885"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.656911079851822,
            "unit": "iter/sec",
            "range": "stddev: 0.001683194456977928",
            "extra": "mean: 73.22300000000074 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.945002506291683,
            "unit": "iter/sec",
            "range": "stddev: 0.002866259207175019",
            "extra": "mean: 202.22436666668386 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.5545699570516223,
            "unit": "iter/sec",
            "range": "stddev: 0.007990318965892007",
            "extra": "mean: 391.45531999998866 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 10.063122613781413,
            "unit": "iter/sec",
            "range": "stddev: 0.03238295952298954",
            "extra": "mean: 99.37273333333962 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 142.10271633080112,
            "unit": "iter/sec",
            "range": "stddev: 0.0002688899159316743",
            "extra": "mean: 7.037163157895579 msec\nrounds: 133"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 145.8977526412519,
            "unit": "iter/sec",
            "range": "stddev: 0.00013547519470432544",
            "extra": "mean: 6.854115172417362 msec\nrounds: 145"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 144.27144015684505,
            "unit": "iter/sec",
            "range": "stddev: 0.00007228722610607305",
            "extra": "mean: 6.931378787879622 msec\nrounds: 132"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 46.073835006218914,
            "unit": "iter/sec",
            "range": "stddev: 0.00027915733681009857",
            "extra": "mean: 21.704292682929974 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 31.942203776491837,
            "unit": "iter/sec",
            "range": "stddev: 0.0006138031873994318",
            "extra": "mean: 31.306543749995086 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 158.72439509152358,
            "unit": "iter/sec",
            "range": "stddev: 0.00043064119006415875",
            "extra": "mean: 6.3002287671241755 msec\nrounds: 73"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.523548306484999,
            "unit": "iter/sec",
            "range": "stddev: 0.003072362204046673",
            "extra": "mean: 105.002879999995 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.134540888352033,
            "unit": "iter/sec",
            "range": "stddev: 0.006851236355354932",
            "extra": "mean: 194.75937999998223 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 45.48074971680158,
            "unit": "iter/sec",
            "range": "stddev: 0.0012149660019855318",
            "extra": "mean: 21.98732444444684 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7034381849685254,
            "unit": "iter/sec",
            "range": "stddev: 0.011008478401531767",
            "extra": "mean: 1.4215890200000216 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 25.973953112028738,
            "unit": "iter/sec",
            "range": "stddev: 0.0007306871941971253",
            "extra": "mean: 38.50010799999836 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 117.10583220651719,
            "unit": "iter/sec",
            "range": "stddev: 0.0005966025918111483",
            "extra": "mean: 8.539284347823862 msec\nrounds: 115"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 248.9712981637625,
            "unit": "iter/sec",
            "range": "stddev: 0.0003031714601277048",
            "extra": "mean: 4.016527235770942 msec\nrounds: 246"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797993080365,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2852.1709884794345,
            "unit": "iter/sec",
            "range": "stddev: 0.00002910594414187821",
            "extra": "mean: 350.61011560640185 usec\nrounds: 346"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 27.97121426397035,
            "unit": "iter/sec",
            "range": "stddev: 0.00040431844256565765",
            "extra": "mean: 35.75104000000806 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 20.472982438763072,
            "unit": "iter/sec",
            "range": "stddev: 0.005268786367130162",
            "extra": "mean: 48.84486190476201 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.6822427003702947,
            "unit": "iter/sec",
            "range": "stddev: 0.011870172300478559",
            "extra": "mean: 372.8223400000104 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.218948224645333,
            "unit": "iter/sec",
            "range": "stddev: 0.025251635634051865",
            "extra": "mean: 237.02590000000896 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 108.98149959122293,
            "unit": "iter/sec",
            "range": "stddev: 0.0009728002271180706",
            "extra": "mean: 9.175869333335337 msec\nrounds: 75"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.087694701539403,
            "unit": "iter/sec",
            "range": "stddev: 0.07804041815243568",
            "extra": "mean: 478.99724000000106 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.1614646983965566,
            "unit": "iter/sec",
            "range": "stddev: 0.07668815279952532",
            "extra": "mean: 462.6492400000018 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.9977167053654352,
            "unit": "iter/sec",
            "range": "stddev: 0.00320505179005794",
            "extra": "mean: 1.0022885200000018 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 38.65456349334594,
            "unit": "iter/sec",
            "range": "stddev: 0.0019414140885805548",
            "extra": "mean: 25.870166666663863 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 15.41630181419048,
            "unit": "iter/sec",
            "range": "stddev: 0.00044687824964351685",
            "extra": "mean: 64.86639999999966 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.473699348542357,
            "unit": "iter/sec",
            "range": "stddev: 0.0029034150277325644",
            "extra": "mean: 287.87753333333893 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.544064779960166,
            "unit": "iter/sec",
            "range": "stddev: 0.002524346738983844",
            "extra": "mean: 117.04031111110818 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 51.38996493765851,
            "unit": "iter/sec",
            "range": "stddev: 0.0006647208437384835",
            "extra": "mean: 19.459051999998564 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 28.91144032632276,
            "unit": "iter/sec",
            "range": "stddev: 0.006603713767630778",
            "extra": "mean: 34.58838400000218 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 42.44707600211076,
            "unit": "iter/sec",
            "range": "stddev: 0.0007796876144049421",
            "extra": "mean: 23.558748780487804 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 37.00874302336919,
            "unit": "iter/sec",
            "range": "stddev: 0.0013343204885990173",
            "extra": "mean: 27.020642105260084 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 222.31535049165976,
            "unit": "iter/sec",
            "range": "stddev: 0.0003134113266305184",
            "extra": "mean: 4.498114942528519 msec\nrounds: 174"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 89.44546720006444,
            "unit": "iter/sec",
            "range": "stddev: 0.001666744965526259",
            "extra": "mean: 11.179996385543832 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 315.4586488227561,
            "unit": "iter/sec",
            "range": "stddev: 0.00012283715156602038",
            "extra": "mean: 3.169987583893637 msec\nrounds: 298"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 361.7891680322612,
            "unit": "iter/sec",
            "range": "stddev: 0.00011577115480880143",
            "extra": "mean: 2.7640407407411067 msec\nrounds: 216"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2705.6837866210935,
            "unit": "iter/sec",
            "range": "stddev: 0.00003628458627986307",
            "extra": "mean: 369.5923392617945 usec\nrounds: 731"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 15.024729766149942,
            "unit": "iter/sec",
            "range": "stddev: 0.001347653403944721",
            "extra": "mean: 66.55693749999791 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.594436891954609,
            "unit": "iter/sec",
            "range": "stddev: 0.004211682565909832",
            "extra": "mean: 178.74900000000102 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.8054507439157166,
            "unit": "iter/sec",
            "range": "stddev: 0.04283020519852397",
            "extra": "mean: 356.44896000000585 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 12.419976538664468,
            "unit": "iter/sec",
            "range": "stddev: 0.02154525977720519",
            "extra": "mean: 80.51544999999903 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 173.81467363658177,
            "unit": "iter/sec",
            "range": "stddev: 0.00006033705785632732",
            "extra": "mean: 5.753254193548914 msec\nrounds: 155"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 176.3161471435751,
            "unit": "iter/sec",
            "range": "stddev: 0.0001273436808128675",
            "extra": "mean: 5.67163028571453 msec\nrounds: 175"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 172.58338120330086,
            "unit": "iter/sec",
            "range": "stddev: 0.00016571345851573846",
            "extra": "mean: 5.794300662252142 msec\nrounds: 151"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 53.61194268570612,
            "unit": "iter/sec",
            "range": "stddev: 0.00044906799975165336",
            "extra": "mean: 18.652560416666592 msec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 36.953502569117965,
            "unit": "iter/sec",
            "range": "stddev: 0.000473040582106878",
            "extra": "mean: 27.06103428571071 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 207.54966628121184,
            "unit": "iter/sec",
            "range": "stddev: 0.0003533472363320359",
            "extra": "mean: 4.818123863639879 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 12.076278232249024,
            "unit": "iter/sec",
            "range": "stddev: 0.0018496532618223602",
            "extra": "mean: 82.80696923076484 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.485124560250697,
            "unit": "iter/sec",
            "range": "stddev: 0.0012367130708213715",
            "extra": "mean: 154.1990428571418 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 51.2566007948978,
            "unit": "iter/sec",
            "range": "stddev: 0.0010544794753261737",
            "extra": "mean: 19.509682352941795 msec\nrounds: 51"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8908551527070919,
            "unit": "iter/sec",
            "range": "stddev: 0.06824561037248698",
            "extra": "mean: 1.1225169400000028 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 33.583858742624926,
            "unit": "iter/sec",
            "range": "stddev: 0.0005545039277202145",
            "extra": "mean: 29.77620909091043 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 143.7798131293345,
            "unit": "iter/sec",
            "range": "stddev: 0.00013486718086390599",
            "extra": "mean: 6.9550792857163355 msec\nrounds: 140"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 288.3433069345678,
            "unit": "iter/sec",
            "range": "stddev: 0.00019746867055694018",
            "extra": "mean: 3.4680881294980934 msec\nrounds: 278"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797993681981,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1939.1618481448977,
            "unit": "iter/sec",
            "range": "stddev: 0.0001300120146892502",
            "extra": "mean: 515.6867132862848 usec\nrounds: 286"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 13.87941618734075,
            "unit": "iter/sec",
            "range": "stddev: 0.012463263794965115",
            "extra": "mean: 72.04914000000144 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 11.028106231541896,
            "unit": "iter/sec",
            "range": "stddev: 0.0028901255605248755",
            "extra": "mean: 90.67739999999844 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 0.8647846726810023,
            "unit": "iter/sec",
            "range": "stddev: 0.3932321148385518",
            "extra": "mean: 1.1563572199999839 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 2.4082369023099868,
            "unit": "iter/sec",
            "range": "stddev: 0.1741807053694114",
            "extra": "mean: 415.24153999998816 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 78.75762302781466,
            "unit": "iter/sec",
            "range": "stddev: 0.0010104534053527717",
            "extra": "mean: 12.697183606554914 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.7018347412272128,
            "unit": "iter/sec",
            "range": "stddev: 0.07833868772881214",
            "extra": "mean: 587.601119999988 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.9490340840454083,
            "unit": "iter/sec",
            "range": "stddev: 0.07816215647964858",
            "extra": "mean: 513.0746599999952 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.8612781339947408,
            "unit": "iter/sec",
            "range": "stddev: 0.015609686897134217",
            "extra": "mean: 1.1610651200000235 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 33.31648999673357,
            "unit": "iter/sec",
            "range": "stddev: 0.0004242069581107684",
            "extra": "mean: 30.015166666657933 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.429831146735017,
            "unit": "iter/sec",
            "range": "stddev: 0.0015169217217666378",
            "extra": "mean: 74.46109999998878 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.9642851073131395,
            "unit": "iter/sec",
            "range": "stddev: 0.003607333724962778",
            "extra": "mean: 337.3494666666564 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 5.439589973032712,
            "unit": "iter/sec",
            "range": "stddev: 0.049784425293171196",
            "extra": "mean: 183.83738571429018 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 29.53087055376888,
            "unit": "iter/sec",
            "range": "stddev: 0.0013336176513827416",
            "extra": "mean: 33.8628689655197 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 15.824952290238208,
            "unit": "iter/sec",
            "range": "stddev: 0.025767454211669805",
            "extra": "mean: 63.19134375001312 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 30.468260603551002,
            "unit": "iter/sec",
            "range": "stddev: 0.001827952879606204",
            "extra": "mean: 32.82104000001406 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 26.936229054917813,
            "unit": "iter/sec",
            "range": "stddev: 0.0019021205377908884",
            "extra": "mean: 37.12472142857085 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 130.94279553974403,
            "unit": "iter/sec",
            "range": "stddev: 0.00031070962689139524",
            "extra": "mean: 7.636922641509345 msec\nrounds: 106"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 78.39752274457804,
            "unit": "iter/sec",
            "range": "stddev: 0.0007656466515195635",
            "extra": "mean: 12.75550508474657 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 150.1687677953103,
            "unit": "iter/sec",
            "range": "stddev: 0.00034187048027267783",
            "extra": "mean: 6.659174305559092 msec\nrounds: 144"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 233.80659550668233,
            "unit": "iter/sec",
            "range": "stddev: 0.00021047033153684397",
            "extra": "mean: 4.277039310344945 msec\nrounds: 145"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1667.4542778906455,
            "unit": "iter/sec",
            "range": "stddev: 0.00004691742033180436",
            "extra": "mean: 599.7165938876686 usec\nrounds: 687"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 10.702857633798327,
            "unit": "iter/sec",
            "range": "stddev: 0.003140231193227397",
            "extra": "mean: 93.4329909090934 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 3.949635511836173,
            "unit": "iter/sec",
            "range": "stddev: 0.009223826186952009",
            "extra": "mean: 253.18792000001622 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.1492084529743667,
            "unit": "iter/sec",
            "range": "stddev: 0.00905928090645839",
            "extra": "mean: 465.2875800000061 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 13.248203688482748,
            "unit": "iter/sec",
            "range": "stddev: 0.027477156365278477",
            "extra": "mean: 75.48193124999614 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 175.59471943613357,
            "unit": "iter/sec",
            "range": "stddev: 0.00020349256364451102",
            "extra": "mean: 5.694932075470042 msec\nrounds: 159"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 178.1386639320843,
            "unit": "iter/sec",
            "range": "stddev: 0.0002837961772195183",
            "extra": "mean: 5.613604469275979 msec\nrounds: 179"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 182.70707592124077,
            "unit": "iter/sec",
            "range": "stddev: 0.00025321455447998393",
            "extra": "mean: 5.4732417721526465 msec\nrounds: 158"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 60.374607351473344,
            "unit": "iter/sec",
            "range": "stddev: 0.0010739673687162256",
            "extra": "mean: 16.56325471697824 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 26.247402769019544,
            "unit": "iter/sec",
            "range": "stddev: 0.0014345023630318668",
            "extra": "mean: 38.09900769230869 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 147.49775814930334,
            "unit": "iter/sec",
            "range": "stddev: 0.000646107230614437",
            "extra": "mean: 6.779764062500249 msec\nrounds: 64"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 8.630799429714939,
            "unit": "iter/sec",
            "range": "stddev: 0.0013189889838004381",
            "extra": "mean: 115.86412222222482 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.642076411920491,
            "unit": "iter/sec",
            "range": "stddev: 0.0051786821381590315",
            "extra": "mean: 215.42083999997885 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 33.983645795256216,
            "unit": "iter/sec",
            "range": "stddev: 0.0016790516586823094",
            "extra": "mean: 29.425918750000335 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7300094610686175,
            "unit": "iter/sec",
            "range": "stddev: 0.009410371545453539",
            "extra": "mean: 1.3698452599999995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 25.980670381237903,
            "unit": "iter/sec",
            "range": "stddev: 0.002588513638245497",
            "extra": "mean: 38.49015384615156 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 115.9367393328976,
            "unit": "iter/sec",
            "range": "stddev: 0.0004457941550190503",
            "extra": "mean: 8.625393518517258 msec\nrounds: 108"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 258.8735461712643,
            "unit": "iter/sec",
            "range": "stddev: 0.0002277116591819413",
            "extra": "mean: 3.8628898734149715 msec\nrounds: 237"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "2294eef80f90f7201b208207d802cb3678858f1d",
          "message": "feat(vectorize): trace streamlines through a u/v raster into line features (#1901)\n\npyramids could read and draw a vector field but not return its flow lines as\ndata. The nearest route was `analysis.plot_vector_field(kind=\"streamplot\")`,\nwhich on the ERA-Interim wind field hands back a matplotlib LineCollection of\n2687 two-point segments -- no time, no CRS, no link from one segment to the\nnext -- and needs the [viz] extra.\n\n`ds.vector.trace_streamlines(u_band, v_band, seeds=, duration=, step=, rng=)`\nfollows the flow with fourth-order Runge-Kutta over bilinearly interpolated\ncomponents and returns one LineString per path with a `timestamps` column, one\nvalue per vertex. That is the column `WebMap.trips()` reads, so the result\nanimates unchanged in Digital-Earth's web tier, which lists `streamlines` as\nabsent for exactly this reason.\n\nPlaced on `.vector`, not beside `plot_vector_field` as the issue suggests:\n`contour` is the structural twin -- it walks a band and emits derived lines --\nwhile `transect` on `.analysis` samples geometry the caller already has. This\nderives new geometry. The `u_band`/`v_band` names are kept so the pairing with\n`plot_vector_field` stays obvious.\n\nExecuted before and after, on the issue's own data:\n\n  # before\n  AttributeError: '_Vector' object has no attribute 'trace_streamlines'\n  # after\n  (2, 241, 480) 4326 fastest 78.72 m/s\n  -> FeatureCollection of 200 paths, EPSG:4326, LineStrings\n  -> first path: 166 vertices, timestamps 0.0 .. 86400.0 s\n\nBehaviour the two review rounds pinned down, each measured rather than\nreasoned:\n\n- the no-data domain is judged in stored units through `_domain_read`. A\n  `-9999` sentinel at `scale=0.01` reads back as `-99.99`, so comparing a\n  physical read against it counted every gap cell as data and let the\n  sentinel's magnitude set the default step\n- a seeds frame is read in the CRS it declares and reprojected into the\n  raster's, the policy `sample` already follows\n- both directions of the affine map carry the rotation terms. The inverse was\n  fixed first and the forward seed placement still divided by gt[1]/gt[5],\n  which put 15 of 30 seeds outside a rotated raster\n- the default step is half the SHORTER cell extent, so a 1000 m x 10 m raster\n  traces instead of returning nothing\n- a gap is any non-finite cell, not only NaN, and the step count is bounded by\n  `_MAX_STEPS`\n- on a projected CRS the components move a parcel in grid units, documented\n  rather than scale-corrected: #1894's own definition of done requires\n  36,000 m in EPSG:32633, and the scale-corrected figure there is 35,989\n\nNo new dependency -- the integrator is numpy, and scipy was already core.\n\nCloses #1894",
          "timestamp": "2026-12-23T13:52:00Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/2294eef80f90f7201b208207d802cb3678858f1d"
        },
        "date": 1798041562341,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2402.8758379310766,
            "unit": "iter/sec",
            "range": "stddev: 0.00005508930376210791",
            "extra": "mean: 416.1679867991097 usec\nrounds: 303"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 17.279525352174023,
            "unit": "iter/sec",
            "range": "stddev: 0.0013801106633173062",
            "extra": "mean: 57.871959999999945 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 12.293490634535335,
            "unit": "iter/sec",
            "range": "stddev: 0.0018406169538756907",
            "extra": "mean: 81.34386153846023 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.2817020365468696,
            "unit": "iter/sec",
            "range": "stddev: 0.017489416649995662",
            "extra": "mean: 438.2693199999949 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.536466807960253,
            "unit": "iter/sec",
            "range": "stddev: 0.006655175946966252",
            "extra": "mean: 282.7681000000041 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 90.08742340959238,
            "unit": "iter/sec",
            "range": "stddev: 0.00038664971072712193",
            "extra": "mean: 11.100328571429888 msec\nrounds: 56"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.8540498622978676,
            "unit": "iter/sec",
            "range": "stddev: 0.07210526247724133",
            "extra": "mean: 539.3598199999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.043565464250454,
            "unit": "iter/sec",
            "range": "stddev: 0.07114379841536861",
            "extra": "mean: 489.34082000000103 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.9065086286114435,
            "unit": "iter/sec",
            "range": "stddev: 0.00802723187175958",
            "extra": "mean: 1.1031334600000036 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 35.14242639711776,
            "unit": "iter/sec",
            "range": "stddev: 0.0006515593628617061",
            "extra": "mean: 28.45563333333227 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 14.177599959169989,
            "unit": "iter/sec",
            "range": "stddev: 0.0006448013414947647",
            "extra": "mean: 70.53379999999265 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.2127058661761434,
            "unit": "iter/sec",
            "range": "stddev: 0.002301581310749186",
            "extra": "mean: 311.2640999999883 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.17644297590176,
            "unit": "iter/sec",
            "range": "stddev: 0.029416797227859295",
            "extra": "mean: 161.90548571429173 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 30.92402893811006,
            "unit": "iter/sec",
            "range": "stddev: 0.007824964096175852",
            "extra": "mean: 32.33731290322339 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 20.353688303164837,
            "unit": "iter/sec",
            "range": "stddev: 0.001351801721549211",
            "extra": "mean: 49.131144444444885 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 32.387165897285435,
            "unit": "iter/sec",
            "range": "stddev: 0.0014105026533072402",
            "extra": "mean: 30.876428125000466 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 28.78786510085617,
            "unit": "iter/sec",
            "range": "stddev: 0.0014254944872715929",
            "extra": "mean: 34.73685862069221 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 141.74191607689195,
            "unit": "iter/sec",
            "range": "stddev: 0.00027228162671925985",
            "extra": "mean: 7.055076068377129 msec\nrounds: 117"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 97.91830013830543,
            "unit": "iter/sec",
            "range": "stddev: 0.000551847544495618",
            "extra": "mean: 10.212595588235729 msec\nrounds: 68"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 162.27275663410057,
            "unit": "iter/sec",
            "range": "stddev: 0.00014991243456369664",
            "extra": "mean: 6.16246387096783 msec\nrounds: 155"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 246.70718269345022,
            "unit": "iter/sec",
            "range": "stddev: 0.0001538894263251894",
            "extra": "mean: 4.053388268158229 msec\nrounds: 179"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1718.8429662591711,
            "unit": "iter/sec",
            "range": "stddev: 0.00003683147523970232",
            "extra": "mean: 581.7867132890939 usec\nrounds: 715"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 11.45688958623202,
            "unit": "iter/sec",
            "range": "stddev: 0.0010493904543645502",
            "extra": "mean: 87.28372499999655 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.173926167753715,
            "unit": "iter/sec",
            "range": "stddev: 0.004841661659187477",
            "extra": "mean: 239.5825800000125 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.191871619448992,
            "unit": "iter/sec",
            "range": "stddev: 0.030041902238775443",
            "extra": "mean: 456.23110000000224 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.488518618697828,
            "unit": "iter/sec",
            "range": "stddev: 0.02438817308193187",
            "extra": "mean: 69.02016874999717 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 183.68795506084052,
            "unit": "iter/sec",
            "range": "stddev: 0.0001618395201349318",
            "extra": "mean: 5.444015094341833 msec\nrounds: 159"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 189.0254083686084,
            "unit": "iter/sec",
            "range": "stddev: 0.00023231255417915678",
            "extra": "mean: 5.290294086020189 msec\nrounds: 186"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 190.3279410275761,
            "unit": "iter/sec",
            "range": "stddev: 0.00013487980002543888",
            "extra": "mean: 5.254089308175265 msec\nrounds: 159"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 66.09517970256461,
            "unit": "iter/sec",
            "range": "stddev: 0.0006146338675197102",
            "extra": "mean: 15.129696363639637 msec\nrounds: 55"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 28.340278004454436,
            "unit": "iter/sec",
            "range": "stddev: 0.0007766592914991427",
            "extra": "mean: 35.285468965506375 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 156.01521311326846,
            "unit": "iter/sec",
            "range": "stddev: 0.0003720252098018307",
            "extra": "mean: 6.409631343284395 msec\nrounds: 67"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 8.803467862060204,
            "unit": "iter/sec",
            "range": "stddev: 0.004542103536919699",
            "extra": "mean: 113.59160000000026 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.810842484357912,
            "unit": "iter/sec",
            "range": "stddev: 0.0036660288508134652",
            "extra": "mean: 207.86379999998417 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 37.83799427542469,
            "unit": "iter/sec",
            "range": "stddev: 0.0006656018739775693",
            "extra": "mean: 26.428462162157672 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7218242299965263,
            "unit": "iter/sec",
            "range": "stddev: 0.0041324334443647",
            "extra": "mean: 1.3853788200000055 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 27.17112578804627,
            "unit": "iter/sec",
            "range": "stddev: 0.0016382558353123387",
            "extra": "mean: 36.80377500000174 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 109.2066960238311,
            "unit": "iter/sec",
            "range": "stddev: 0.000507558438562699",
            "extra": "mean: 9.15694766355517 msec\nrounds: 107"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 269.0024902573538,
            "unit": "iter/sec",
            "range": "stddev: 0.0002873152398498319",
            "extra": "mean: 3.7174377049197695 msec\nrounds: 244"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "293fcf19d521847449aa21b1fcb3f6917b0dea03",
          "message": "feat(vectorize): trace particles through a flow that changes in time (#1912)\n\nAdds `ds.vector.trace_particles(u_bands, v_bands, times, *, seeds,\nduration, step, rng, wrap)`. Where `trace_streamlines` reads one band\npair and holds the field steady, this takes one pair per time step and\ninterpolates in time as well as between cells, so a parcel sees the\nflow as it changes while it moves. It returns the same shape the steady\ntracer does: one `LineString` per path with one timestamp per vertex. A\nnegative `duration` traces backwards from the last step.\n\n- carries a stage time through the shared `_integrate_paths` rather\n  than adding a second RK4 loop, so the two tracers cannot drift apart;\n  threading it leaves the steady path bit-identical (two schemes side\n  by side, max difference 0.000e+00)\n- samples the two bracketing steps at the parcels and blends the\n  readings, which is exact rather than approximate because both\n  operations are linear, and costs O(parcels) per stage instead of\n  O(cells): 12.88 s to 1.81 s on a 400x400 grid\n- accepts each component either as a band index or as an array the\n  caller already read, which is the only way a staggered pair reaches\n  the de-staggering, since a GDAL raster has one size for every band\n  while a WRF `U` of (60, 74) and `V` of (61, 73) do not\n- brings an Arakawa-C pair onto common cells, and refuses an array\n  that is neither the dataset's grid nor a single stagger of it\n- continues a path across the grid's longitude seam when the columns\n  close the globe, measured against the cell size rather than a fixed\n  number of degrees, and returns the crossing unwrapped so the line\n  stays continuous and its length and bounds are the path's\n- treats a gap in either component, at any time step, as a gap\n  throughout, since a parcel may pass that cell at any moment\n- lifts the CRS setup into a shared `_crs_scaling` and points\n  `trace_streamlines` at it, deleting its own copy of the same 28\n  lines; its output is identical to a verbatim transcription of the\n  deleted block across four CRSs, and that method's 53 exact-value\n  tests pass unchanged\n\nVerified against the issue's definition of done: a flow growing evenly\nfrom 0 to 10 m/s over 3600 s carries a parcel 18,000 m, against 0 m by\nthe first step alone and 36,000 m by the last; an unchanging flow\nreproduces `trace_streamlines` exactly, geometry and timestamps, to\n1e-9; and forwards then backwards closes on the start to within a\nmillimetre. The committed WRF fixture traces end to end, and an\nabsolute CF time origin gives the same path as a relative one.\n\nCloses #1909",
          "timestamp": "2026-12-23T18:26:35Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/293fcf19d521847449aa21b1fcb3f6917b0dea03"
        },
        "date": 1798059370618,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1883.0840208559323,
            "unit": "iter/sec",
            "range": "stddev: 0.000050607044198648734",
            "extra": "mean: 531.043749999781 usec\nrounds: 288"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.3001800291242,
            "unit": "iter/sec",
            "range": "stddev: 0.0022943841707513467",
            "extra": "mean: 46.94795999999428 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 17.859789933150093,
            "unit": "iter/sec",
            "range": "stddev: 0.0015260557529715843",
            "extra": "mean: 55.99170000000223 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.210335333510019,
            "unit": "iter/sec",
            "range": "stddev: 0.02425715558310755",
            "extra": "mean: 452.4200399999927 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.369844474937748,
            "unit": "iter/sec",
            "range": "stddev: 0.0352315174032475",
            "extra": "mean: 296.74960000000397 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 82.60300764323391,
            "unit": "iter/sec",
            "range": "stddev: 0.0014616363331273275",
            "extra": "mean: 12.106096721308802 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1878655730542622,
            "unit": "iter/sec",
            "range": "stddev: 0.07638236287053538",
            "extra": "mean: 841.8461000000036 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.46783927453511,
            "unit": "iter/sec",
            "range": "stddev: 0.07135443804080857",
            "extra": "mean: 681.2735000000032 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.5986218049908077,
            "unit": "iter/sec",
            "range": "stddev: 0.013633257952166359",
            "extra": "mean: 1.6705037999999945 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 32.35101280238643,
            "unit": "iter/sec",
            "range": "stddev: 0.00028239577427659673",
            "extra": "mean: 30.910933333321584 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.881064834691387,
            "unit": "iter/sec",
            "range": "stddev: 0.002510877299540832",
            "extra": "mean: 77.63333333334306 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.841961639391305,
            "unit": "iter/sec",
            "range": "stddev: 0.006865777038558547",
            "extra": "mean: 351.86963333332716 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.616294610366717,
            "unit": "iter/sec",
            "range": "stddev: 0.008735540617823622",
            "extra": "mean: 151.141999999993 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 36.52801241952393,
            "unit": "iter/sec",
            "range": "stddev: 0.008155411589720942",
            "extra": "mean: 27.37625000000022 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 22.582160734823663,
            "unit": "iter/sec",
            "range": "stddev: 0.0008020594202881506",
            "extra": "mean: 44.282742105272185 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 27.675882208282932,
            "unit": "iter/sec",
            "range": "stddev: 0.0009493908497042743",
            "extra": "mean: 36.13254285714212 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 24.0989960467773,
            "unit": "iter/sec",
            "range": "stddev: 0.0006636300701205715",
            "extra": "mean: 41.495504545457095 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 164.2003101222475,
            "unit": "iter/sec",
            "range": "stddev: 0.00039335676460195156",
            "extra": "mean: 6.090122480618324 msec\nrounds: 129"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 114.08678841284025,
            "unit": "iter/sec",
            "range": "stddev: 0.0015182018475305007",
            "extra": "mean: 8.765256818180816 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 261.88052236835006,
            "unit": "iter/sec",
            "range": "stddev: 0.00011109603632180325",
            "extra": "mean: 3.818535227272238 msec\nrounds: 264"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 251.50901898697686,
            "unit": "iter/sec",
            "range": "stddev: 0.0001923334345748984",
            "extra": "mean: 3.976000558659012 msec\nrounds: 179"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2072.918060440046,
            "unit": "iter/sec",
            "range": "stddev: 0.00004635617136309689",
            "extra": "mean: 482.41173594083926 usec\nrounds: 818"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.285595027165096,
            "unit": "iter/sec",
            "range": "stddev: 0.002748600556223438",
            "extra": "mean: 75.26949285713565 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.858213524120094,
            "unit": "iter/sec",
            "range": "stddev: 0.0016460932573915726",
            "extra": "mean: 205.8369799999923 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.4505446997241487,
            "unit": "iter/sec",
            "range": "stddev: 0.02578917921032571",
            "extra": "mean: 408.07254000001194 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 9.755547126039827,
            "unit": "iter/sec",
            "range": "stddev: 0.04743075497203507",
            "extra": "mean: 102.5057833333373 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 137.19626568914157,
            "unit": "iter/sec",
            "range": "stddev: 0.00014562764292356002",
            "extra": "mean: 7.288828125000091 msec\nrounds: 128"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 139.63745865896558,
            "unit": "iter/sec",
            "range": "stddev: 0.00020581024442564388",
            "extra": "mean: 7.161402173912979 msec\nrounds: 138"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 133.5037993610245,
            "unit": "iter/sec",
            "range": "stddev: 0.0003032607606266657",
            "extra": "mean: 7.490423529414122 msec\nrounds: 119"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 44.16662654863659,
            "unit": "iter/sec",
            "range": "stddev: 0.00027421537127898343",
            "extra": "mean: 22.641530000005616 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 30.45447788366713,
            "unit": "iter/sec",
            "range": "stddev: 0.00040651589100103",
            "extra": "mean: 32.83589375000595 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 140.46106235675458,
            "unit": "iter/sec",
            "range": "stddev: 0.00027429516214321365",
            "extra": "mean: 7.119410769228824 msec\nrounds: 65"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.446617166393334,
            "unit": "iter/sec",
            "range": "stddev: 0.0045325211588003395",
            "extra": "mean: 105.85799999999305 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.129940538859299,
            "unit": "iter/sec",
            "range": "stddev: 0.005334148369035812",
            "extra": "mean: 194.93403333333012 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 43.09628723330696,
            "unit": "iter/sec",
            "range": "stddev: 0.00045383773896726684",
            "extra": "mean: 23.203854999999862 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6887615873805587,
            "unit": "iter/sec",
            "range": "stddev: 0.012945594748605195",
            "extra": "mean: 1.4518812000000139 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 23.9901544406157,
            "unit": "iter/sec",
            "range": "stddev: 0.0016443479600167506",
            "extra": "mean: 41.68376666666992 msec\nrounds: 24"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 116.89718171823687,
            "unit": "iter/sec",
            "range": "stddev: 0.00022723078009652652",
            "extra": "mean: 8.554526168221491 msec\nrounds: 107"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 248.81578549004658,
            "unit": "iter/sec",
            "range": "stddev: 0.00014033256041450726",
            "extra": "mean: 4.01903761061817 msec\nrounds: 226"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "3787fe48e228bd85664c1b3b334f063de1c51097",
          "message": "feat(cli): expose the uncovered class operations across the CLI groups (#1920)\n\nWire the remaining CLI-coverage gaps as ~42 thin forwarding verbs over\nexisting, already-tested library methods. No library behaviour change:\nCLI handlers + argparse registration + per-verb smoke tests + reference\ndocs only.\n\n- mesh: `advanced` selection parity with nc (reduce, cumulative, interp,\n  pad, rolling-exp, groupby-bins, assign/rename/drop/set/reset coords,\n  update); analysis stats/weighted/combine/extract-series; read mesh1d\n  and combine-partitions; inspect dim-values.\n- nc: whole-container reproject/resample, import bytes, calc curvefit\n  (named-model registry), advanced update/broadcast-like, inspect\n  curvilinear-coords.\n- raster: normalize, data-extent, fill-domain, extract-series,\n  change-no-data, streamlines, particles, set-metadata.\n- vector: tess geodesic-azimuth/geodesic-segmentize, inspect schema, plot.\n- collection: plot and animate.\n- Operations that are not CLI-shaped stay library-only (to_xarray /\n  from_xarray, open_arrow, collection curvefit/groupby/interp_like, nc\n  combine/chunk/broadcast-equals, raster fill_gaps/get-tile, mesh\n  voronoi); Mesh2d.aspect_ratios is deferred to a follow-up.\n\nCloses #1914, #1915, #1916, #1917, #1918, #1919\nRefs #1924",
          "timestamp": "2026-12-23T21:13:51Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/3787fe48e228bd85664c1b3b334f063de1c51097"
        },
        "date": 1798067565183,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1814.3023240964576,
            "unit": "iter/sec",
            "range": "stddev: 0.0001665823394628882",
            "extra": "mean: 551.1760563378052 usec\nrounds: 284"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 20.90183911101872,
            "unit": "iter/sec",
            "range": "stddev: 0.0030447921475771447",
            "extra": "mean: 47.84268000000225 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 18.250158573600032,
            "unit": "iter/sec",
            "range": "stddev: 0.0007414559542028555",
            "extra": "mean: 54.7940444444445 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.3960024711411685,
            "unit": "iter/sec",
            "range": "stddev: 0.005894793525897519",
            "extra": "mean: 417.36183999998957 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.382098686934054,
            "unit": "iter/sec",
            "range": "stddev: 0.023715757245349533",
            "extra": "mean: 295.6743999999958 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 84.97887482782693,
            "unit": "iter/sec",
            "range": "stddev: 0.0004273810970984066",
            "extra": "mean: 11.767630508477183 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1683832319433798,
            "unit": "iter/sec",
            "range": "stddev: 0.06315571932513227",
            "extra": "mean: 855.8835599999952 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.4574420225190816,
            "unit": "iter/sec",
            "range": "stddev: 0.06473119626480855",
            "extra": "mean: 686.1336400000141 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.6040314046558184,
            "unit": "iter/sec",
            "range": "stddev: 0.007606887199950015",
            "extra": "mean: 1.6555430600000136 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 34.54545663911358,
            "unit": "iter/sec",
            "range": "stddev: 0.0003093619454902973",
            "extra": "mean: 28.94736666667086 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.832396497099573,
            "unit": "iter/sec",
            "range": "stddev: 0.0007623790680063149",
            "extra": "mean: 77.92776666665684 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.87587686683977,
            "unit": "iter/sec",
            "range": "stddev: 0.00007606874085027466",
            "extra": "mean: 347.72003333330304 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.311713340735233,
            "unit": "iter/sec",
            "range": "stddev: 0.03652356856899923",
            "extra": "mean: 158.43558571427658 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 38.8843043214095,
            "unit": "iter/sec",
            "range": "stddev: 0.005889859390984201",
            "extra": "mean: 25.71731749999202 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 22.9226597483016,
            "unit": "iter/sec",
            "range": "stddev: 0.0013024521385203093",
            "extra": "mean: 43.624955000001364 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 27.99039649495755,
            "unit": "iter/sec",
            "range": "stddev: 0.0009133603367269407",
            "extra": "mean: 35.726539285720705 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 24.399044221120235,
            "unit": "iter/sec",
            "range": "stddev: 0.0009520099895901314",
            "extra": "mean: 40.9852120000005 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 164.7769884698425,
            "unit": "iter/sec",
            "range": "stddev: 0.0004891721177542849",
            "extra": "mean: 6.068808571428771 msec\nrounds: 140"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 136.81015480654017,
            "unit": "iter/sec",
            "range": "stddev: 0.00045771750326625713",
            "extra": "mean: 7.309398936168701 msec\nrounds: 94"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 272.30729409977226,
            "unit": "iter/sec",
            "range": "stddev: 0.00010641427855121653",
            "extra": "mean: 3.6723217543838698 msec\nrounds: 285"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 258.67310537759926,
            "unit": "iter/sec",
            "range": "stddev: 0.0001638584064503356",
            "extra": "mean: 3.865883152174809 msec\nrounds: 184"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2138.0416715678953,
            "unit": "iter/sec",
            "range": "stddev: 0.00004907687424922874",
            "extra": "mean: 467.71773127633554 usec\nrounds: 908"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.242536199180957,
            "unit": "iter/sec",
            "range": "stddev: 0.0018099830507540126",
            "extra": "mean: 75.51423571429235 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.873926548139518,
            "unit": "iter/sec",
            "range": "stddev: 0.002045684927276982",
            "extra": "mean: 205.17338333334578 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 1.8191736978336104,
            "unit": "iter/sec",
            "range": "stddev: 0.16508917944063065",
            "extra": "mean: 549.7001200000113 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 10.37844210762293,
            "unit": "iter/sec",
            "range": "stddev: 0.0107725333802859",
            "extra": "mean: 96.3535749999996 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 136.115272531068,
            "unit": "iter/sec",
            "range": "stddev: 0.000500365900555225",
            "extra": "mean: 7.346714159292832 msec\nrounds: 113"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 141.85923551249545,
            "unit": "iter/sec",
            "range": "stddev: 0.0003768017204634816",
            "extra": "mean: 7.049241428570343 msec\nrounds: 140"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 138.8897671439921,
            "unit": "iter/sec",
            "range": "stddev: 0.0003006564065464159",
            "extra": "mean: 7.1999544715433474 msec\nrounds: 123"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 44.25414180043904,
            "unit": "iter/sec",
            "range": "stddev: 0.0005158982686131772",
            "extra": "mean: 22.596755000004975 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 30.746577484405336,
            "unit": "iter/sec",
            "range": "stddev: 0.0008401645413640323",
            "extra": "mean: 32.52394516128503 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 136.17190514232038,
            "unit": "iter/sec",
            "range": "stddev: 0.0006535277957973967",
            "extra": "mean: 7.3436587301532406 msec\nrounds: 63"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 8.905830549297095,
            "unit": "iter/sec",
            "range": "stddev: 0.007140625779528337",
            "extra": "mean: 112.28598999999235 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.928282645289098,
            "unit": "iter/sec",
            "range": "stddev: 0.012833728483317909",
            "extra": "mean: 202.9104400000051 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 40.50582458568125,
            "unit": "iter/sec",
            "range": "stddev: 0.0028161428776569686",
            "extra": "mean: 24.68780749999837 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6135369140435695,
            "unit": "iter/sec",
            "range": "stddev: 0.2253588035201432",
            "extra": "mean: 1.6298937799999862 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 24.13133742691554,
            "unit": "iter/sec",
            "range": "stddev: 0.0015552062312651298",
            "extra": "mean: 41.43989130435112 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 118.74033154074185,
            "unit": "iter/sec",
            "range": "stddev: 0.00013035741262636686",
            "extra": "mean: 8.421738317758384 msec\nrounds: 107"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 249.38716467393124,
            "unit": "iter/sec",
            "range": "stddev: 0.0001772535328823135",
            "extra": "mean: 4.009829460579819 msec\nrounds: 241"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798170428372,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1921.1414638163385,
            "unit": "iter/sec",
            "range": "stddev: 0.00003524199403069825",
            "extra": "mean: 520.5238754326319 usec\nrounds: 289"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 20.398147358664595,
            "unit": "iter/sec",
            "range": "stddev: 0.0008710352019353738",
            "extra": "mean: 49.02405999999928 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 16.432946666099426,
            "unit": "iter/sec",
            "range": "stddev: 0.0010289022087019016",
            "extra": "mean: 60.85335882352518 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.1035883472817813,
            "unit": "iter/sec",
            "range": "stddev: 0.01416010169585989",
            "extra": "mean: 475.3781799999899 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.266916058682745,
            "unit": "iter/sec",
            "range": "stddev: 0.012981437469984855",
            "extra": "mean: 306.09907999999564 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 76.71833605353096,
            "unit": "iter/sec",
            "range": "stddev: 0.001553807418377553",
            "extra": "mean: 13.034693548387708 msec\nrounds: 62"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1549155968048337,
            "unit": "iter/sec",
            "range": "stddev: 0.0786893232526486",
            "extra": "mean: 865.8641399999965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.446756705666696,
            "unit": "iter/sec",
            "range": "stddev: 0.07615699517390681",
            "extra": "mean: 691.2012199999992 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.5955252518428652,
            "unit": "iter/sec",
            "range": "stddev: 0.0026537703681769427",
            "extra": "mean: 1.679189919999999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 31.844632162667644,
            "unit": "iter/sec",
            "range": "stddev: 0.00018433790530096662",
            "extra": "mean: 31.402466666653105 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.688863153991461,
            "unit": "iter/sec",
            "range": "stddev: 0.002882823659793926",
            "extra": "mean: 78.80926666668604 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.7596116122616983,
            "unit": "iter/sec",
            "range": "stddev: 0.005232126730429976",
            "extra": "mean: 362.3698333333323 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.183207010413766,
            "unit": "iter/sec",
            "range": "stddev: 0.020814135178278233",
            "extra": "mean: 161.72837142858043 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 35.92525391670094,
            "unit": "iter/sec",
            "range": "stddev: 0.00561384657506544",
            "extra": "mean: 27.8355722222222 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 22.06197999768162,
            "unit": "iter/sec",
            "range": "stddev: 0.0011721788322759416",
            "extra": "mean: 45.32684736841774 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 27.772980877012674,
            "unit": "iter/sec",
            "range": "stddev: 0.0014555865283542705",
            "extra": "mean: 36.00621785714355 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 24.301466496296804,
            "unit": "iter/sec",
            "range": "stddev: 0.0016781952724606664",
            "extra": "mean: 41.149780000000646 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 159.83218112776814,
            "unit": "iter/sec",
            "range": "stddev: 0.0003830796066122398",
            "extra": "mean: 6.256562307690781 msec\nrounds: 130"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 122.5284265950065,
            "unit": "iter/sec",
            "range": "stddev: 0.0012087350982921239",
            "extra": "mean: 8.161371428569 msec\nrounds: 91"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 247.3546088961282,
            "unit": "iter/sec",
            "range": "stddev: 0.00016794537595580264",
            "extra": "mean: 4.042778925619012 msec\nrounds: 242"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 249.9133806140722,
            "unit": "iter/sec",
            "range": "stddev: 0.00024288028158679428",
            "extra": "mean: 4.0013863905280305 msec\nrounds: 169"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1985.932770117747,
            "unit": "iter/sec",
            "range": "stddev: 0.00003953161701279027",
            "extra": "mean: 503.54171855510975 usec\nrounds: 803"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 12.937518577468708,
            "unit": "iter/sec",
            "range": "stddev: 0.001599078970783356",
            "extra": "mean: 77.29457499999626 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.7638488659416405,
            "unit": "iter/sec",
            "range": "stddev: 0.002244124751437381",
            "extra": "mean: 209.914300000014 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.446802716401291,
            "unit": "iter/sec",
            "range": "stddev: 0.007486374679822126",
            "extra": "mean: 408.69661999998925 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 9.859578243394486,
            "unit": "iter/sec",
            "range": "stddev: 0.03084374419623375",
            "extra": "mean: 101.42421666666716 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 135.5016152433233,
            "unit": "iter/sec",
            "range": "stddev: 0.00021881228228149335",
            "extra": "mean: 7.379985826768762 msec\nrounds: 127"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 138.5200917832328,
            "unit": "iter/sec",
            "range": "stddev: 0.00017901841572788595",
            "extra": "mean: 7.219169343064537 msec\nrounds: 137"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 135.46910472866023,
            "unit": "iter/sec",
            "range": "stddev: 0.0001913683890848021",
            "extra": "mean: 7.381756910573552 msec\nrounds: 123"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 43.476346359335025,
            "unit": "iter/sec",
            "range": "stddev: 0.0003107316909730227",
            "extra": "mean: 23.00101282051004 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 29.458946824367583,
            "unit": "iter/sec",
            "range": "stddev: 0.0005617291292959241",
            "extra": "mean: 33.94554482758457 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 148.09891481644974,
            "unit": "iter/sec",
            "range": "stddev: 0.00022927222524875314",
            "extra": "mean: 6.752243939392643 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.418710173572801,
            "unit": "iter/sec",
            "range": "stddev: 0.0021400073832862684",
            "extra": "mean: 106.17164999999886 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.989289243316725,
            "unit": "iter/sec",
            "range": "stddev: 0.006744579127507999",
            "extra": "mean: 200.4293500000074 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 40.36734699791448,
            "unit": "iter/sec",
            "range": "stddev: 0.0005721377375962014",
            "extra": "mean: 24.772497435901933 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6906043580947068,
            "unit": "iter/sec",
            "range": "stddev: 0.00795785798138021",
            "extra": "mean: 1.4480070800000135 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 24.85098603245238,
            "unit": "iter/sec",
            "range": "stddev: 0.0015593256291101495",
            "extra": "mean: 40.239852000001974 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 118.57677932804049,
            "unit": "iter/sec",
            "range": "stddev: 0.00024205526300164338",
            "extra": "mean: 8.433354368931864 msec\nrounds: 103"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 248.00479099212103,
            "unit": "iter/sec",
            "range": "stddev: 0.0002457776716552561",
            "extra": "mean: 4.032180168776535 msec\nrounds: 237"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798178060936,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1876.9085560675048,
            "unit": "iter/sec",
            "range": "stddev: 0.000051032978208155105",
            "extra": "mean: 532.7910071949366 usec\nrounds: 278"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.428253065955428,
            "unit": "iter/sec",
            "range": "stddev: 0.00024165180115396718",
            "extra": "mean: 46.66735999999787 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 17.85382183373745,
            "unit": "iter/sec",
            "range": "stddev: 0.0026377510026709544",
            "extra": "mean: 56.01041666666302 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.2917009944378535,
            "unit": "iter/sec",
            "range": "stddev: 0.008402359775980115",
            "extra": "mean: 436.3570999999922 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.4528812913223295,
            "unit": "iter/sec",
            "range": "stddev: 0.02077415052258505",
            "extra": "mean: 289.6132000000023 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 81.16543417800688,
            "unit": "iter/sec",
            "range": "stddev: 0.0006767504942724221",
            "extra": "mean: 12.320515624999473 msec\nrounds: 64"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.1808760896091408,
            "unit": "iter/sec",
            "range": "stddev: 0.07098474688188443",
            "extra": "mean: 846.8288999999913 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.4588330869996449,
            "unit": "iter/sec",
            "range": "stddev: 0.08164565031543644",
            "extra": "mean: 685.4793799999982 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.5989138505667547,
            "unit": "iter/sec",
            "range": "stddev: 0.0034091829574038205",
            "extra": "mean: 1.669689219999998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 33.0566856044765,
            "unit": "iter/sec",
            "range": "stddev: 0.00015139637823445378",
            "extra": "mean: 30.251066666664883 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.740779497879807,
            "unit": "iter/sec",
            "range": "stddev: 0.000559163565819579",
            "extra": "mean: 78.48813333331843 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.8212670874743027,
            "unit": "iter/sec",
            "range": "stddev: 0.003419206709657827",
            "extra": "mean: 354.45066666666963 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.13201349043001,
            "unit": "iter/sec",
            "range": "stddev: 0.03213509708609757",
            "extra": "mean: 163.0785714285626 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 37.766467272960725,
            "unit": "iter/sec",
            "range": "stddev: 0.004374051421889375",
            "extra": "mean: 26.478515789480788 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 23.03716447521755,
            "unit": "iter/sec",
            "range": "stddev: 0.0008195967067406336",
            "extra": "mean: 43.40812000000085 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 27.85343293080208,
            "unit": "iter/sec",
            "range": "stddev: 0.0014824683824826862",
            "extra": "mean: 35.90221724138489 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 24.03915959867572,
            "unit": "iter/sec",
            "range": "stddev: 0.0018887459922547034",
            "extra": "mean: 41.59879199999523 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 164.30446777677676,
            "unit": "iter/sec",
            "range": "stddev: 0.00021752551083034096",
            "extra": "mean: 6.086261764704994 msec\nrounds: 136"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 97.39949903826245,
            "unit": "iter/sec",
            "range": "stddev: 0.0013078545893067577",
            "extra": "mean: 10.26699325842692 msec\nrounds: 89"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 268.34085527314886,
            "unit": "iter/sec",
            "range": "stddev: 0.00009066832925175706",
            "extra": "mean: 3.726603610106565 msec\nrounds: 277"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 255.98395213344477,
            "unit": "iter/sec",
            "range": "stddev: 0.00018241745820838482",
            "extra": "mean: 3.9064948863618554 msec\nrounds: 176"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2122.5560955134324,
            "unit": "iter/sec",
            "range": "stddev: 0.00003504733337806118",
            "extra": "mean: 471.13006912456024 usec\nrounds: 868"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.210075777714351,
            "unit": "iter/sec",
            "range": "stddev: 0.001131410426420668",
            "extra": "mean: 75.69979285713251 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.900710622642601,
            "unit": "iter/sec",
            "range": "stddev: 0.0014804971101158853",
            "extra": "mean: 204.05204000002186 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.2162728593585976,
            "unit": "iter/sec",
            "range": "stddev: 0.0861616750333539",
            "extra": "mean: 451.2079799999924 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 10.124565055013113,
            "unit": "iter/sec",
            "range": "stddev: 0.026457351632217976",
            "extra": "mean: 98.76967499999978 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 140.95664752072574,
            "unit": "iter/sec",
            "range": "stddev: 0.000490390936391612",
            "extra": "mean: 7.094379850747824 msec\nrounds: 134"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 146.19408403958042,
            "unit": "iter/sec",
            "range": "stddev: 0.00016309010012677301",
            "extra": "mean: 6.8402220689673126 msec\nrounds: 145"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 142.9960374578142,
            "unit": "iter/sec",
            "range": "stddev: 0.0001482283776899119",
            "extra": "mean: 6.993200775196403 msec\nrounds: 129"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 45.8819598176853,
            "unit": "iter/sec",
            "range": "stddev: 0.0004204091857787032",
            "extra": "mean: 21.79505853659171 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 30.94266739523403,
            "unit": "iter/sec",
            "range": "stddev: 0.0008676842749766196",
            "extra": "mean: 32.317834375003684 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 156.8128314712711,
            "unit": "iter/sec",
            "range": "stddev: 0.000319104547945253",
            "extra": "mean: 6.37702916666743 msec\nrounds: 72"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.516242751359089,
            "unit": "iter/sec",
            "range": "stddev: 0.002661372689859753",
            "extra": "mean: 105.08348999999839 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.129330073587508,
            "unit": "iter/sec",
            "range": "stddev: 0.004383939666406978",
            "extra": "mean: 194.95723333331702 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 43.42816827981326,
            "unit": "iter/sec",
            "range": "stddev: 0.0013279681319039315",
            "extra": "mean: 23.026529545452426 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6872078310136184,
            "unit": "iter/sec",
            "range": "stddev: 0.009081998568234117",
            "extra": "mean: 1.4551638599999932 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 25.81687685158489,
            "unit": "iter/sec",
            "range": "stddev: 0.0008393147003673214",
            "extra": "mean: 38.73435217391953 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 120.0796707912646,
            "unit": "iter/sec",
            "range": "stddev: 0.00017484206408073738",
            "extra": "mean: 8.327804310342486 msec\nrounds: 116"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 247.93620935300223,
            "unit": "iter/sec",
            "range": "stddev: 0.00034262716249529123",
            "extra": "mean: 4.033295510202133 msec\nrounds: 245"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798179942064,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2590.874429936792,
            "unit": "iter/sec",
            "range": "stddev: 0.00005386646330700648",
            "extra": "mean: 385.97007575716293 usec\nrounds: 264"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 25.317609410043676,
            "unit": "iter/sec",
            "range": "stddev: 0.0014535319002274413",
            "extra": "mean: 39.49820000000841 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 19.756715801618796,
            "unit": "iter/sec",
            "range": "stddev: 0.0015010239056291023",
            "extra": "mean: 50.615700000000174 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.4255842868709308,
            "unit": "iter/sec",
            "range": "stddev: 0.04242650258140998",
            "extra": "mean: 412.27180000000203 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 2.4466845418176724,
            "unit": "iter/sec",
            "range": "stddev: 0.1447223275945116",
            "extra": "mean: 408.71636000000535 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 106.15217861568395,
            "unit": "iter/sec",
            "range": "stddev: 0.0005747638485208095",
            "extra": "mean: 9.420437837836806 msec\nrounds: 74"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.9750266569347643,
            "unit": "iter/sec",
            "range": "stddev: 0.07163466836251224",
            "extra": "mean: 506.32228000000623 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.0555302314231114,
            "unit": "iter/sec",
            "range": "stddev: 0.07143688906858181",
            "extra": "mean: 486.4924799999983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.9083835590714974,
            "unit": "iter/sec",
            "range": "stddev: 0.011778528967275246",
            "extra": "mean: 1.100856559999994 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 36.60951920717432,
            "unit": "iter/sec",
            "range": "stddev: 0.0005395822087530777",
            "extra": "mean: 27.315300000007408 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 14.334629502389351,
            "unit": "iter/sec",
            "range": "stddev: 0.000899763359622309",
            "extra": "mean: 69.76113333332516 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.175675847333876,
            "unit": "iter/sec",
            "range": "stddev: 0.0016373458125803543",
            "extra": "mean: 314.8935999999954 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 7.877370608525999,
            "unit": "iter/sec",
            "range": "stddev: 0.004337915786714478",
            "extra": "mean: 126.94591249999831 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 46.69443970733261,
            "unit": "iter/sec",
            "range": "stddev: 0.0042381062387393",
            "extra": "mean: 21.415826086954116 msec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 27.42258636514957,
            "unit": "iter/sec",
            "range": "stddev: 0.0007917804840424802",
            "extra": "mean: 36.46629047619177 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 37.66731030259233,
            "unit": "iter/sec",
            "range": "stddev: 0.0012602350538798801",
            "extra": "mean: 26.548218918917026 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 34.66218580338036,
            "unit": "iter/sec",
            "range": "stddev: 0.0011357283455963897",
            "extra": "mean: 28.8498828571416 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 222.9708839885416,
            "unit": "iter/sec",
            "range": "stddev: 0.00015742464425120789",
            "extra": "mean: 4.484890502794928 msec\nrounds: 179"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 145.88496445367568,
            "unit": "iter/sec",
            "range": "stddev: 0.0003536022680710716",
            "extra": "mean: 6.854715999999712 msec\nrounds: 100"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 301.57285844279426,
            "unit": "iter/sec",
            "range": "stddev: 0.00007031427237823708",
            "extra": "mean: 3.315948275861474 msec\nrounds: 290"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 335.85594997726673,
            "unit": "iter/sec",
            "range": "stddev: 0.0002517169794355179",
            "extra": "mean: 2.977466976743117 msec\nrounds: 215"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2651.6955814648313,
            "unit": "iter/sec",
            "range": "stddev: 0.00002320999288910797",
            "extra": "mean: 377.1171951222194 usec\nrounds: 820"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 15.598969220114524,
            "unit": "iter/sec",
            "range": "stddev: 0.001222503018674935",
            "extra": "mean: 64.10679999999758 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.200862060222596,
            "unit": "iter/sec",
            "range": "stddev: 0.015015000817764279",
            "extra": "mean: 192.27581666667012 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.6793005332290747,
            "unit": "iter/sec",
            "range": "stddev: 0.03989386563511528",
            "extra": "mean: 373.23173999999426 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 11.159804102514576,
            "unit": "iter/sec",
            "range": "stddev: 0.04629660485356068",
            "extra": "mean: 89.60730769231654 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 170.40433703379256,
            "unit": "iter/sec",
            "range": "stddev: 0.00013632978113373512",
            "extra": "mean: 5.868395238095918 msec\nrounds: 147"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 171.37504899774873,
            "unit": "iter/sec",
            "range": "stddev: 0.0000972030546335273",
            "extra": "mean: 5.835155151512963 msec\nrounds: 165"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 166.88012930282773,
            "unit": "iter/sec",
            "range": "stddev: 0.0001997088399884528",
            "extra": "mean: 5.99232517482868 msec\nrounds: 143"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 52.387361933099,
            "unit": "iter/sec",
            "range": "stddev: 0.00044698982823686913",
            "extra": "mean: 19.088573333336473 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 37.08449770227636,
            "unit": "iter/sec",
            "range": "stddev: 0.0006308290165979229",
            "extra": "mean: 26.965445454546817 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 203.75540618890926,
            "unit": "iter/sec",
            "range": "stddev: 0.00027621538845384104",
            "extra": "mean: 4.907845238093278 msec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 11.966724130211603,
            "unit": "iter/sec",
            "range": "stddev: 0.0007557364757819219",
            "extra": "mean: 83.56505833332999 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.292115601624663,
            "unit": "iter/sec",
            "range": "stddev: 0.0035652138612248052",
            "extra": "mean: 158.92905714284618 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 51.96845290730853,
            "unit": "iter/sec",
            "range": "stddev: 0.001171802056027368",
            "extra": "mean: 19.242443137255023 msec\nrounds: 51"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.8931598921620281,
            "unit": "iter/sec",
            "range": "stddev: 0.021073120626360697",
            "extra": "mean: 1.1196203599999877 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 33.43710329358052,
            "unit": "iter/sec",
            "range": "stddev: 0.001076170737284718",
            "extra": "mean: 29.906896875004918 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 147.36517305263183,
            "unit": "iter/sec",
            "range": "stddev: 0.0005502366616971877",
            "extra": "mean: 6.785863846153444 msec\nrounds: 130"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 284.25769474692976,
            "unit": "iter/sec",
            "range": "stddev: 0.000057492617797018985",
            "extra": "mean: 3.5179346715320565 msec\nrounds: 274"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798181713228,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 1804.2416079972008,
            "unit": "iter/sec",
            "range": "stddev: 0.00007402408032042081",
            "extra": "mean: 554.2494949498756 usec\nrounds: 297"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 21.658288518739663,
            "unit": "iter/sec",
            "range": "stddev: 0.0014747521571389925",
            "extra": "mean: 46.17169999996804 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 18.058258222069977,
            "unit": "iter/sec",
            "range": "stddev: 0.002347476829090915",
            "extra": "mean: 55.37632631578199 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.1913841873836697,
            "unit": "iter/sec",
            "range": "stddev: 0.035650985920480646",
            "extra": "mean: 456.33258000000296 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.3724742697075283,
            "unit": "iter/sec",
            "range": "stddev: 0.033687296937647965",
            "extra": "mean: 296.5182000000027 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 84.57207225687964,
            "unit": "iter/sec",
            "range": "stddev: 0.000437729231224111",
            "extra": "mean: 11.824234328355997 msec\nrounds: 67"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.198670070761803,
            "unit": "iter/sec",
            "range": "stddev: 0.06511417810266876",
            "extra": "mean: 834.2579200000046 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.4957719313969444,
            "unit": "iter/sec",
            "range": "stddev: 0.06502206205041017",
            "extra": "mean: 668.5511200000064 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.605699066123485,
            "unit": "iter/sec",
            "range": "stddev: 0.009606497923903208",
            "extra": "mean: 1.65098488000001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 33.81215095995801,
            "unit": "iter/sec",
            "range": "stddev: 0.000041407889734177676",
            "extra": "mean: 29.5751666666888 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.43109980113379,
            "unit": "iter/sec",
            "range": "stddev: 0.0001702086170980946",
            "extra": "mean: 74.45406666664667 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.8322179901543008,
            "unit": "iter/sec",
            "range": "stddev: 0.007034204981604422",
            "extra": "mean: 353.08016666666236 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.374228593132173,
            "unit": "iter/sec",
            "range": "stddev: 0.025253755019694905",
            "extra": "mean: 156.88172857142848 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 38.77566499791573,
            "unit": "iter/sec",
            "range": "stddev: 0.004699634261316164",
            "extra": "mean: 25.789370731714126 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 24.03654103643678,
            "unit": "iter/sec",
            "range": "stddev: 0.0008976693611303619",
            "extra": "mean: 41.6033238095327 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 29.081174281774736,
            "unit": "iter/sec",
            "range": "stddev: 0.0006463585172336476",
            "extra": "mean: 34.386506896549335 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 25.236585711255085,
            "unit": "iter/sec",
            "range": "stddev: 0.0007989185862500439",
            "extra": "mean: 39.625011538467234 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 175.40205708584855,
            "unit": "iter/sec",
            "range": "stddev: 0.00026610637576023505",
            "extra": "mean: 5.701187412588675 msec\nrounds: 143"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 94.5980319405119,
            "unit": "iter/sec",
            "range": "stddev: 0.0013115155503860634",
            "extra": "mean: 10.571044444443107 msec\nrounds: 90"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 274.48720727848945,
            "unit": "iter/sec",
            "range": "stddev: 0.00008741928369828803",
            "extra": "mean: 3.6431570342198834 msec\nrounds: 263"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 260.97400020421384,
            "unit": "iter/sec",
            "range": "stddev: 0.00019311448198963132",
            "extra": "mean: 3.8317993333339473 msec\nrounds: 150"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2266.826574585918,
            "unit": "iter/sec",
            "range": "stddev: 0.000027582618261534174",
            "extra": "mean: 441.14534883757943 usec\nrounds: 946"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.657887669141028,
            "unit": "iter/sec",
            "range": "stddev: 0.0020475621954002842",
            "extra": "mean: 73.21776428571931 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.872294719261443,
            "unit": "iter/sec",
            "range": "stddev: 0.009451615345109986",
            "extra": "mean: 205.24209999997348 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.476983497790948,
            "unit": "iter/sec",
            "range": "stddev: 0.03071926730573901",
            "extra": "mean: 403.71686000000864 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 10.423949858715917,
            "unit": "iter/sec",
            "range": "stddev: 0.019381097991973874",
            "extra": "mean: 95.93292500000435 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 141.816036450834,
            "unit": "iter/sec",
            "range": "stddev: 0.00021560110742361622",
            "extra": "mean: 7.051388721801492 msec\nrounds: 133"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 145.03881238620704,
            "unit": "iter/sec",
            "range": "stddev: 0.00015813825843374247",
            "extra": "mean: 6.894706206895958 msec\nrounds: 145"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 142.28110135282395,
            "unit": "iter/sec",
            "range": "stddev: 0.00018658930524259915",
            "extra": "mean: 7.028340310075568 msec\nrounds: 129"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 44.93715538819607,
            "unit": "iter/sec",
            "range": "stddev: 0.0005410973124156401",
            "extra": "mean: 22.253299999996806 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 31.87275901089383,
            "unit": "iter/sec",
            "range": "stddev: 0.0005388828975046743",
            "extra": "mean: 31.374754838707524 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 157.25824345565118,
            "unit": "iter/sec",
            "range": "stddev: 0.00028981974956313083",
            "extra": "mean: 6.358967123284781 msec\nrounds: 73"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.522234274196073,
            "unit": "iter/sec",
            "range": "stddev: 0.0039625853735087",
            "extra": "mean: 105.0173700000073 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.139627841261079,
            "unit": "iter/sec",
            "range": "stddev: 0.00576545504133914",
            "extra": "mean: 194.5666166666721 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 44.764542575564754,
            "unit": "iter/sec",
            "range": "stddev: 0.0005907097374069101",
            "extra": "mean: 22.33910909090494 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7062358663664509,
            "unit": "iter/sec",
            "range": "stddev: 0.011347165198774309",
            "extra": "mean: 1.415957539999988 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 24.665607879636713,
            "unit": "iter/sec",
            "range": "stddev: 0.0027101498405794717",
            "extra": "mean: 40.54228076923148 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 118.6816958944914,
            "unit": "iter/sec",
            "range": "stddev: 0.0005050404539124266",
            "extra": "mean: 8.425899145298741 msec\nrounds: 117"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 247.09724814667146,
            "unit": "iter/sec",
            "range": "stddev: 0.0003838137215507254",
            "extra": "mean: 4.046989626555542 msec\nrounds: 241"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1c772df5a4f0d5ab349251fb02acc2bc49a110f1",
          "message": "fix(io,errors)!: unify archive detection and complete the error facade (#1988)\n\nFour audit findings with two roots: the archive-detection vocabulary and\nthe public error facade. Each was verified against the code before any\nfix was written; #1960 reproduced with a different mechanism than its\ntitle stated.\n\n- Derive every archive matcher from the single vocabulary in\n  `base.remote`, so a newly supported extension is declared in one\n  place. The lookahead anchors a match to the end of a path segment\n  while still allowing the documented mid-path member form\n  (`bundle.zip/internal.asc`), and matching the longest extension first\n  makes the `zip -> tar -> gzip` precedence explicit rather than a\n  consequence of statement order. `.tgz` and every uppercase spelling\n  now resolve, and a directory merely named `data.zip.d` no longer\n  becomes an archive.\n- Classify archives for `load_resource` by that same vocabulary instead\n  of `sniff_format`, which knew only `.zip`, and route zip, tar and gzip\n  containers through one `_load_archive`. `_resource._is_archive` asks\n  the shared classifier rather than keeping a second suffix table -- the\n  drift that made `.tgz` an archive on one side and an unknown kind on\n  the other, which silently degraded a member listing to `[]`.\n- Validate tar members against the destination before extracting, and\n  refuse an escaping member by name, with `filter=\"data\"` as a second\n  guard (tarslip, CWE-22).\n- Re-export the ten `*Error` / `*Warning` classes that were unreachable\n  from `pyramids.errors` -- three more than reported -- which broke the\n  module's own documented `filterwarnings` recipe with AttributeError.\n  Five move back to `base/_errors.py`, and `NoMeshTopologyError` gains\n  `_PyramidsError` while staying a `ValueError`. A reachability guard\n  walks every such class and fails if one is unreachable.\n- Name `.tgz` in all nine places that list the recognised extensions,\n  including the refusal users read.\n\nBREAKING CHANGE: `load_resource` on an archive holding several readable\nmembers now reads the first and warns which ones it skipped, instead of\nextracting and returning the extraction directory `Path`. An archive\nwith no readable member still returns the directory. The member chosen\nis the first in sorted order, mirroring the multi-layer vector policy\nwhere `layer=None` reads the first and warns that others exist.\n\nCloses #1950, #1951, #1952, #1960",
          "timestamp": "2026-12-25T19:04:18Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/1c772df5a4f0d5ab349251fb02acc2bc49a110f1"
        },
        "date": 1798233971395,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2201.129597616807,
            "unit": "iter/sec",
            "range": "stddev: 0.00007074663066359531",
            "extra": "mean: 454.31218638044464 usec\nrounds: 279"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 16.14494283883104,
            "unit": "iter/sec",
            "range": "stddev: 0.0028380775007035776",
            "extra": "mean: 61.938899999995556 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 11.446659330630448,
            "unit": "iter/sec",
            "range": "stddev: 0.002650182441178802",
            "extra": "mean: 87.36173333332904 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.1197207242509823,
            "unit": "iter/sec",
            "range": "stddev: 0.02125304471958367",
            "extra": "mean: 471.760259999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.2139145530679865,
            "unit": "iter/sec",
            "range": "stddev: 0.02112373417303635",
            "extra": "mean: 311.14703999999165 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 83.01380584447189,
            "unit": "iter/sec",
            "range": "stddev: 0.0005624589190204314",
            "extra": "mean: 12.04618906249788 msec\nrounds: 64"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.7143414744667094,
            "unit": "iter/sec",
            "range": "stddev: 0.06934285304557038",
            "extra": "mean: 583.3143599999971 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.82319387759823,
            "unit": "iter/sec",
            "range": "stddev: 0.07048892699123849",
            "extra": "mean: 548.4880200000134 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.858546733136978,
            "unit": "iter/sec",
            "range": "stddev: 0.008713787561572688",
            "extra": "mean: 1.164758959999972 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 32.72583279062681,
            "unit": "iter/sec",
            "range": "stddev: 0.0004949229131969061",
            "extra": "mean: 30.556900000002923 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.538407107118797,
            "unit": "iter/sec",
            "range": "stddev: 0.0015322172964250824",
            "extra": "mean: 73.86393333335188 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.029959940899868,
            "unit": "iter/sec",
            "range": "stddev: 0.003798310251022983",
            "extra": "mean: 330.0373666666398 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 5.97445561756071,
            "unit": "iter/sec",
            "range": "stddev: 0.0018043724478804155",
            "extra": "mean: 167.3792666666903 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 28.095147024908137,
            "unit": "iter/sec",
            "range": "stddev: 0.00988961088390467",
            "extra": "mean: 35.59333571429387 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 18.080842838488177,
            "unit": "iter/sec",
            "range": "stddev: 0.0009604978431058246",
            "extra": "mean: 55.307156250002265 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 29.617308829151895,
            "unit": "iter/sec",
            "range": "stddev: 0.000984614153231333",
            "extra": "mean: 33.76404000000548 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 27.001787132574854,
            "unit": "iter/sec",
            "range": "stddev: 0.0009636046233677478",
            "extra": "mean: 37.03458571427681 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 132.67678427655423,
            "unit": "iter/sec",
            "range": "stddev: 0.000304470824584565",
            "extra": "mean: 7.537113636365946 msec\nrounds: 110"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 53.89327418675532,
            "unit": "iter/sec",
            "range": "stddev: 0.0023021546292146867",
            "extra": "mean: 18.555191071426083 msec\nrounds: 56"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 154.30882942575352,
            "unit": "iter/sec",
            "range": "stddev: 0.00016794664199857727",
            "extra": "mean: 6.480510569106191 msec\nrounds: 123"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 231.82620173093514,
            "unit": "iter/sec",
            "range": "stddev: 0.0001889278079240319",
            "extra": "mean: 4.313576258996952 msec\nrounds: 139"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1609.5334272055659,
            "unit": "iter/sec",
            "range": "stddev: 0.000043992526968739277",
            "extra": "mean: 621.2980625920746 usec\nrounds: 671"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 10.607091071807703,
            "unit": "iter/sec",
            "range": "stddev: 0.0017941987383548132",
            "extra": "mean: 94.27655454546559 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 3.9165805932807256,
            "unit": "iter/sec",
            "range": "stddev: 0.013026472201165876",
            "extra": "mean: 255.32475999998493 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.1234245623060897,
            "unit": "iter/sec",
            "range": "stddev: 0.020859977505522445",
            "extra": "mean: 470.9373799999639 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 13.907874586436161,
            "unit": "iter/sec",
            "range": "stddev: 0.029741259604622265",
            "extra": "mean: 71.90171250000077 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 175.69491020893878,
            "unit": "iter/sec",
            "range": "stddev: 0.00018657992478141963",
            "extra": "mean: 5.691684516135308 msec\nrounds: 155"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 181.4734946618735,
            "unit": "iter/sec",
            "range": "stddev: 0.00016267523014681346",
            "extra": "mean: 5.510446590909753 msec\nrounds: 176"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 181.37009355121967,
            "unit": "iter/sec",
            "range": "stddev: 0.00018141346720487955",
            "extra": "mean: 5.513588157893274 msec\nrounds: 152"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 63.022199867184895,
            "unit": "iter/sec",
            "range": "stddev: 0.00048080644311638513",
            "extra": "mean: 15.867424528300086 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 27.244989671629366,
            "unit": "iter/sec",
            "range": "stddev: 0.000493166981779773",
            "extra": "mean: 36.70399629629207 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 192.47762447583918,
            "unit": "iter/sec",
            "range": "stddev: 0.0007189203153863824",
            "extra": "mean: 5.195409090917606 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 8.616996067298356,
            "unit": "iter/sec",
            "range": "stddev: 0.00073466939468095",
            "extra": "mean: 116.0497222222274 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.5414724997938976,
            "unit": "iter/sec",
            "range": "stddev: 0.0074144629693975814",
            "extra": "mean: 220.1929000000291 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 38.47817818652205,
            "unit": "iter/sec",
            "range": "stddev: 0.000750482578007256",
            "extra": "mean: 25.988756410257363 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7372194312405244,
            "unit": "iter/sec",
            "range": "stddev: 0.004919585804995007",
            "extra": "mean: 1.356448239999986 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 26.41095643854308,
            "unit": "iter/sec",
            "range": "stddev: 0.001407236946471725",
            "extra": "mean: 37.863074074085425 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 116.45626900733224,
            "unit": "iter/sec",
            "range": "stddev: 0.00041751402670213704",
            "extra": "mean: 8.586914285713883 msec\nrounds: 112"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 260.2421280168385,
            "unit": "iter/sec",
            "range": "stddev: 0.00010547982173038511",
            "extra": "mean: 3.842575403223328 msec\nrounds: 248"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fed10bc3810953e36e32a912b58da91c1c4b4a49",
          "message": "fix(netcdf): keep every variable's dates and write every CF grid mapping (#2050)\n\nWhole-file operations and variable copies could lose a variable's dates\nor give it another variable's:\n\n- keep the time units in `to_crs`, `crop` and `resample`, which dropped\n  them on every file\n- write a variable whose dates differ from the container's on its own\n  time dimension, such as `time_2`, with a warning; `update`,\n  `variables.set` and `variables.add` could silently change its dates\n- keep the separate time axes of a grouped file apart in `cumsum`,\n  `pad`, `weighted` and the other whole-file operations\n- bring the dates along when `variables.add` copies into a container\n  that has no time dimension\n\nOther fixes:\n\n- write `sinusoidal`, `lambert_cylindrical_equal_area` and\n  `vertical_perspective` grids as such, not as `latitude_longitude`\n- accept grids named `yc`/`xc`, `ydim`/`xdim`, `north`/`east` and\n  similar, without attributes, in whole-file operations\n- refuse a bad `rolling_exp` or `coarsen` option on a mesh in the same\n  words as on a NetCDF cube\n\nDeclarations, docs and guards:\n\n- declare the `datetime64[ns]` range and the written CF version once;\n  files still claim `CF-1.8`\n- correct the public API page, state where an operation lives on each\n  class, and hold both with tests\n- document and type `shape` on `DatasetCollection`, and publish the\n  `attach_data` documentation\n\n`LabeledDataset.variables` is unchanged, since it is already deprecated\nin favour of `variable_names`.\n\nCloses #2027, #2028, #2029, #2030, #2031, #2032, #2033, #2035, #2036, #2037, #2038",
          "timestamp": "2026-12-26T00:40:07Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/fed10bc3810953e36e32a912b58da91c1c4b4a49"
        },
        "date": 1798253422053,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2213.7349789031373,
            "unit": "iter/sec",
            "range": "stddev: 0.00007905747071020135",
            "extra": "mean: 451.7252559723661 usec\nrounds: 293"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 16.680377937330352,
            "unit": "iter/sec",
            "range": "stddev: 0.0025994350457393322",
            "extra": "mean: 59.950680000002876 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 11.95759239855785,
            "unit": "iter/sec",
            "range": "stddev: 0.0015793090705189694",
            "extra": "mean: 83.62887500000464 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.2203731941093885,
            "unit": "iter/sec",
            "range": "stddev: 0.026021102282242053",
            "extra": "mean: 450.37474000000657 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.321767382210702,
            "unit": "iter/sec",
            "range": "stddev: 0.03228134474720555",
            "extra": "mean: 301.04456000000823 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 88.62831528865559,
            "unit": "iter/sec",
            "range": "stddev: 0.0005435881440829065",
            "extra": "mean: 11.283075806451665 msec\nrounds: 62"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.7819788761373179,
            "unit": "iter/sec",
            "range": "stddev: 0.06681373139120714",
            "extra": "mean: 561.1738799999898 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 1.9067071819062522,
            "unit": "iter/sec",
            "range": "stddev: 0.06918594681766055",
            "extra": "mean: 524.4643799999949 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 0.8774110883808983,
            "unit": "iter/sec",
            "range": "stddev: 0.0118331168344166",
            "extra": "mean: 1.1397166200000015 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 33.87315857041578,
            "unit": "iter/sec",
            "range": "stddev: 0.00023585930124282392",
            "extra": "mean: 29.52190000000125 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.246688217553773,
            "unit": "iter/sec",
            "range": "stddev: 0.0041097556914081925",
            "extra": "mean: 75.49056666668245 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.1030642449113133,
            "unit": "iter/sec",
            "range": "stddev: 0.00337723443514944",
            "extra": "mean: 322.262099999989 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 5.701295603136441,
            "unit": "iter/sec",
            "range": "stddev: 0.035113293838825756",
            "extra": "mean: 175.3987285714272 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 31.16136288543354,
            "unit": "iter/sec",
            "range": "stddev: 0.001465856769198493",
            "extra": "mean: 32.09102258064113 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 19.254710076481715,
            "unit": "iter/sec",
            "range": "stddev: 0.00818106322402827",
            "extra": "mean: 51.93534444444481 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 30.85940148090751,
            "unit": "iter/sec",
            "range": "stddev: 0.0015530553962092878",
            "extra": "mean: 32.40503548387653 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 27.937853112785614,
            "unit": "iter/sec",
            "range": "stddev: 0.001299372183323847",
            "extra": "mean: 35.79373103448508 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 140.15358197214226,
            "unit": "iter/sec",
            "range": "stddev: 0.000150371800285102",
            "extra": "mean: 7.135029914531659 msec\nrounds: 117"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 55.105718871508174,
            "unit": "iter/sec",
            "range": "stddev: 0.0004358726999745842",
            "extra": "mean: 18.146936842104047 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 159.69847290384342,
            "unit": "iter/sec",
            "range": "stddev: 0.0001840317337615935",
            "extra": "mean: 6.261800641024998 msec\nrounds: 156"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 239.2124714524015,
            "unit": "iter/sec",
            "range": "stddev: 0.00019438908987387773",
            "extra": "mean: 4.180384049077391 msec\nrounds: 163"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 1634.786770657566,
            "unit": "iter/sec",
            "range": "stddev: 0.000034671338782305615",
            "extra": "mean: 611.7005703427404 usec\nrounds: 526"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 10.706013928134846,
            "unit": "iter/sec",
            "range": "stddev: 0.003061190018402996",
            "extra": "mean: 93.40544545454516 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.062016594637551,
            "unit": "iter/sec",
            "range": "stddev: 0.0044700177558891175",
            "extra": "mean: 246.1831400000051 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.1264375515263727,
            "unit": "iter/sec",
            "range": "stddev: 0.04403104542517487",
            "extra": "mean: 470.2700999999706 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 13.864696678130038,
            "unit": "iter/sec",
            "range": "stddev: 0.02792707589381392",
            "extra": "mean: 72.1256312500067 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 180.15471132280553,
            "unit": "iter/sec",
            "range": "stddev: 0.00017630389787551048",
            "extra": "mean: 5.550784615386362 msec\nrounds: 156"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 183.41385502246624,
            "unit": "iter/sec",
            "range": "stddev: 0.00022565555339372403",
            "extra": "mean: 5.452150819672324 msec\nrounds: 183"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 181.65520819682092,
            "unit": "iter/sec",
            "range": "stddev: 0.0002880307358354665",
            "extra": "mean: 5.504934374997461 msec\nrounds: 160"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 65.13374978668432,
            "unit": "iter/sec",
            "range": "stddev: 0.0004086199492871135",
            "extra": "mean: 15.353023636364261 msec\nrounds: 55"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 28.172935075160446,
            "unit": "iter/sec",
            "range": "stddev: 0.0007172280150600407",
            "extra": "mean: 35.49505925925629 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 206.14951099920958,
            "unit": "iter/sec",
            "range": "stddev: 0.00036485388623097955",
            "extra": "mean: 4.8508482758604945 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 8.70153979547691,
            "unit": "iter/sec",
            "range": "stddev: 0.0022944717613546935",
            "extra": "mean: 114.92218888889107 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 4.684768048232846,
            "unit": "iter/sec",
            "range": "stddev: 0.0027359226620945203",
            "extra": "mean: 213.4577400000012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 40.60226970748304,
            "unit": "iter/sec",
            "range": "stddev: 0.0010557825913872052",
            "extra": "mean: 24.6291649999975 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7138289045770114,
            "unit": "iter/sec",
            "range": "stddev: 0.012029769797751983",
            "extra": "mean: 1.4008959199999935 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 27.72111206012817,
            "unit": "iter/sec",
            "range": "stddev: 0.0003404946654165287",
            "extra": "mean: 36.07358888889309 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 120.89491506441485,
            "unit": "iter/sec",
            "range": "stddev: 0.000479592615320903",
            "extra": "mean: 8.27164649122904 msec\nrounds: 114"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 264.774357430733,
            "unit": "iter/sec",
            "range": "stddev: 0.0002639129437551805",
            "extra": "mean: 3.7768007812524207 msec\nrounds: 256"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fed10bc3810953e36e32a912b58da91c1c4b4a49",
          "message": "fix(netcdf): keep every variable's dates and write every CF grid mapping (#2050)\n\nWhole-file operations and variable copies could lose a variable's dates\nor give it another variable's:\n\n- keep the time units in `to_crs`, `crop` and `resample`, which dropped\n  them on every file\n- write a variable whose dates differ from the container's on its own\n  time dimension, such as `time_2`, with a warning; `update`,\n  `variables.set` and `variables.add` could silently change its dates\n- keep the separate time axes of a grouped file apart in `cumsum`,\n  `pad`, `weighted` and the other whole-file operations\n- bring the dates along when `variables.add` copies into a container\n  that has no time dimension\n\nOther fixes:\n\n- write `sinusoidal`, `lambert_cylindrical_equal_area` and\n  `vertical_perspective` grids as such, not as `latitude_longitude`\n- accept grids named `yc`/`xc`, `ydim`/`xdim`, `north`/`east` and\n  similar, without attributes, in whole-file operations\n- refuse a bad `rolling_exp` or `coarsen` option on a mesh in the same\n  words as on a NetCDF cube\n\nDeclarations, docs and guards:\n\n- declare the `datetime64[ns]` range and the written CF version once;\n  files still claim `CF-1.8`\n- correct the public API page, state where an operation lives on each\n  class, and hold both with tests\n- document and type `shape` on `DatasetCollection`, and publish the\n  `attach_data` documentation\n\n`LabeledDataset.variables` is unchanged, since it is already deprecated\nin favour of `variable_names`.\n\nCloses #2027, #2028, #2029, #2030, #2031, #2032, #2033, #2035, #2036, #2037, #2038",
          "timestamp": "2026-12-26T00:40:07Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/fed10bc3810953e36e32a912b58da91c1c4b4a49"
        },
        "date": 1798254319855,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2754.6661188053577,
            "unit": "iter/sec",
            "range": "stddev: 0.00004408656240963919",
            "extra": "mean: 363.020401337669 usec\nrounds: 299"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 24.961471968021694,
            "unit": "iter/sec",
            "range": "stddev: 0.0016118394687291207",
            "extra": "mean: 40.06173999999305 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 19.183873591601856,
            "unit": "iter/sec",
            "range": "stddev: 0.001908797852419757",
            "extra": "mean: 52.12711578947075 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.457675751465137,
            "unit": "iter/sec",
            "range": "stddev: 0.024543396457513515",
            "extra": "mean: 406.8884999999909 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 3.775192995416268,
            "unit": "iter/sec",
            "range": "stddev: 0.02437010958278195",
            "extra": "mean: 264.88712000000305 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 91.89724662533345,
            "unit": "iter/sec",
            "range": "stddev: 0.0006652646534999536",
            "extra": "mean: 10.881718840576541 msec\nrounds: 69"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.0455324058561506,
            "unit": "iter/sec",
            "range": "stddev: 0.08357255216239098",
            "extra": "mean: 488.87028000001465 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.115230211714729,
            "unit": "iter/sec",
            "range": "stddev: 0.07947962833113544",
            "extra": "mean: 472.7617799999848 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.0071225722555102,
            "unit": "iter/sec",
            "range": "stddev: 0.010608466747596598",
            "extra": "mean: 992.9277999999954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 41.29938890668269,
            "unit": "iter/sec",
            "range": "stddev: 0.0004598261120627843",
            "extra": "mean: 24.21343333334865 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 15.412935665894592,
            "unit": "iter/sec",
            "range": "stddev: 0.0005229969152363861",
            "extra": "mean: 64.88056666665898 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.355777143734811,
            "unit": "iter/sec",
            "range": "stddev: 0.002534038106127203",
            "extra": "mean: 297.993566666662 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.366790423891954,
            "unit": "iter/sec",
            "range": "stddev: 0.0027459092907006766",
            "extra": "mean: 119.52014444444912 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 47.85264517458903,
            "unit": "iter/sec",
            "range": "stddev: 0.0009246458237372672",
            "extra": "mean: 20.897486363638375 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 26.358889575619887,
            "unit": "iter/sec",
            "range": "stddev: 0.009229327861453864",
            "extra": "mean: 37.93786521739251 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 38.50019073202711,
            "unit": "iter/sec",
            "range": "stddev: 0.0006474064361795234",
            "extra": "mean: 25.97389729729654 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 33.854166058659985,
            "unit": "iter/sec",
            "range": "stddev: 0.0005255480312475505",
            "extra": "mean: 29.538462068959973 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 183.1276522539594,
            "unit": "iter/sec",
            "range": "stddev: 0.0004557752072611034",
            "extra": "mean: 5.46067176470548 msec\nrounds: 170"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 93.35926327024315,
            "unit": "iter/sec",
            "range": "stddev: 0.0009912238137307788",
            "extra": "mean: 10.711309890110657 msec\nrounds: 91"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 302.1999041249017,
            "unit": "iter/sec",
            "range": "stddev: 0.00016391580310998524",
            "extra": "mean: 3.3090678929755444 msec\nrounds: 299"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 351.28976694536345,
            "unit": "iter/sec",
            "range": "stddev: 0.00021452839217105127",
            "extra": "mean: 2.846652803739459 msec\nrounds: 214"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 2742.8607795793278,
            "unit": "iter/sec",
            "range": "stddev: 0.000027921767213592426",
            "extra": "mean: 364.58284993719946 usec\nrounds: 793"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 15.747859447597452,
            "unit": "iter/sec",
            "range": "stddev: 0.0018716478192562387",
            "extra": "mean: 63.500693750004444 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.887913623397113,
            "unit": "iter/sec",
            "range": "stddev: 0.05730387658868771",
            "extra": "mean: 204.58626666667593 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.3716053197194213,
            "unit": "iter/sec",
            "range": "stddev: 0.15580772750984037",
            "extra": "mean: 421.6553200000021 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 11.575002294331512,
            "unit": "iter/sec",
            "range": "stddev: 0.02723605007497424",
            "extra": "mean: 86.39307142856622 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 150.5825050193204,
            "unit": "iter/sec",
            "range": "stddev: 0.00018130737115041625",
            "extra": "mean: 6.640877702703217 msec\nrounds: 148"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 156.1666479166939,
            "unit": "iter/sec",
            "range": "stddev: 0.0002780314233568686",
            "extra": "mean: 6.403415923568031 msec\nrounds: 157"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 149.21383358278732,
            "unit": "iter/sec",
            "range": "stddev: 0.00041122731661193964",
            "extra": "mean: 6.701791489360648 msec\nrounds: 141"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 50.88618838413631,
            "unit": "iter/sec",
            "range": "stddev: 0.0001494346614374437",
            "extra": "mean: 19.65169787233953 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 37.81606643446604,
            "unit": "iter/sec",
            "range": "stddev: 0.0007786786559818815",
            "extra": "mean: 26.443786842107603 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 224.56785548918532,
            "unit": "iter/sec",
            "range": "stddev: 0.00021161487959044074",
            "extra": "mean: 4.45299705882509 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 12.069501761681932,
            "unit": "iter/sec",
            "range": "stddev: 0.0009244199366295839",
            "extra": "mean: 82.85346153846919 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.362073896123908,
            "unit": "iter/sec",
            "range": "stddev: 0.005389177130059429",
            "extra": "mean: 157.1814500000149 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 53.568022112869784,
            "unit": "iter/sec",
            "range": "stddev: 0.0002650042489601358",
            "extra": "mean: 18.6678537037071 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.9064081058989318,
            "unit": "iter/sec",
            "range": "stddev: 0.08165140502265447",
            "extra": "mean: 1.1032557999999881 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 32.10331488797222,
            "unit": "iter/sec",
            "range": "stddev: 0.0006813197910639486",
            "extra": "mean: 31.149431250000248 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 137.14287505537703,
            "unit": "iter/sec",
            "range": "stddev: 0.0005694169530692099",
            "extra": "mean: 7.291665714286719 msec\nrounds: 140"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 276.17727734453626,
            "unit": "iter/sec",
            "range": "stddev: 0.0001898849715611242",
            "extra": "mean: 3.620862692307889 msec\nrounds: 260"
          }
        ]
      }
    ],
    "Benchmarks (macos-15)": [
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "id": "9176b09f525d5a5e7da338eddb15e50e12808e3a",
          "message": "ci(benchmarks): measure on all three runner OSes, and stop gating the probe\n\nBoth limits were softer than they looked.\n\nThe import-timing job was dispatch-only on a cost assumption I never measured.\nThe legs take 26s (ubuntu), 55s (windows) and 37s (macos) -- ~2 min of runner\ntime, against the 434 job-minutes of a full bundle run. It now runs on the same\ntriggers as the benchmark job, which closes a real gap: only this job reports\nwall clock AGAINST cpu, the measurement that separates a loader or filesystem\nstall from a code regression. It carries the same workflow_run guard, so a\nfailed or cancelled bundle still does not start it.\n\nThe suite was ubuntu-only with no stated reason -- `runs-on: ubuntu-latest`\nhardcoded, no comment. The real obstacle was never the runners but the chart:\ngithub-action-benchmark keys its history by `name`, so three OSes appending\n`test_crop` to one series would interleave three machines' timings and make the\ntrend and the 150% alert meaningless. Each leg now passes\n`name: Benchmarks (<os>)`, which renders as three separate charts on the same\n`bench/` page.\n\n- `max-parallel: 1` on the matrix. This is load-bearing: every leg pushes the\n  history to the same `gh-pages` ref, and three concurrent pushes would collide.\n  `fail-fast: false` so one OS failing still records the others.\n- `cache: ${{ !startsWith(matrix.os, 'windows') }}`, matching tests.yml -- the\n  Windows leg pays a cold pixi install to keep the repo inside its 10 GB Actions\n  budget (#1795).\n- The artifact name gains the OS: upload-artifact v4+ rejects a duplicate name,\n  so one name across three legs would have failed the second and third uploads.\n- `e2e` is locked for win-64, osx-arm64 and linux-64, checked in pixi.lock\n  before adding the legs, so every leg can actually install its environment.\n\nRenaming the series away from the default `Benchmark` orphans the single\ndatapoint recorded under that name. Nothing is lost: the suite only began\npassing on 2026-12-15, so there is no history behind it.\n\nVerified: actionlint clean and `SKIP=<lint.yml's set> pre-commit run --all-files`\nexits 0 with every hook passing.",
          "timestamp": "2026-12-15T17:30:48Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/9176b09f525d5a5e7da338eddb15e50e12808e3a"
        },
        "date": 1797358317494,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 2970.7897101659646,
            "unit": "iter/sec",
            "range": "stddev: 0.0003205419793247467",
            "extra": "mean: 336.6108333343239 usec\nrounds: 6"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 18.28749208910549,
            "unit": "iter/sec",
            "range": "stddev: 0.005140991755505274",
            "extra": "mean: 54.682183599999235 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 15.154579871897521,
            "unit": "iter/sec",
            "range": "stddev: 0.014263331428098033",
            "extra": "mean: 65.98665277777765 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 1.8716222769600168,
            "unit": "iter/sec",
            "range": "stddev: 0.06613514568840874",
            "extra": "mean: 534.295841800008 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 4.17220758781471,
            "unit": "iter/sec",
            "range": "stddev: 0.018454242884962068",
            "extra": "mean: 239.68126679999955 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 104.51431056750518,
            "unit": "iter/sec",
            "range": "stddev: 0.0013721491035381722",
            "extra": "mean: 9.568067708336514 msec\nrounds: 24"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.668226226304816,
            "unit": "iter/sec",
            "range": "stddev: 0.12346414015666508",
            "extra": "mean: 599.4390834000001 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.7702659953004947,
            "unit": "iter/sec",
            "range": "stddev: 0.1041595152806826",
            "extra": "mean: 360.97616680001465 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.6016001826664636,
            "unit": "iter/sec",
            "range": "stddev: 0.02041487018406413",
            "extra": "mean: 384.3788168000003 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 18.98057952024094,
            "unit": "iter/sec",
            "range": "stddev: 0.028594601738623042",
            "extra": "mean: 52.68543033333609 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 11.92341983298643,
            "unit": "iter/sec",
            "range": "stddev: 0.023265473655448496",
            "extra": "mean: 83.86855566667843 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.2431963859222384,
            "unit": "iter/sec",
            "range": "stddev: 0.10201437446834286",
            "extra": "mean: 445.7924443333449 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 7.206474048382235,
            "unit": "iter/sec",
            "range": "stddev: 0.01970925661057834",
            "extra": "mean: 138.7641158888913 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 62.80709540514112,
            "unit": "iter/sec",
            "range": "stddev: 0.004931026766677595",
            "extra": "mean: 15.921767971428025 msec\nrounds: 35"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 26.431330997279577,
            "unit": "iter/sec",
            "range": "stddev: 0.009528014570047377",
            "extra": "mean: 37.8338873703683 msec\nrounds: 27"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 48.64779064073708,
            "unit": "iter/sec",
            "range": "stddev: 0.005134436421840694",
            "extra": "mean: 20.555918096773997 msec\nrounds: 31"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 48.434641550803654,
            "unit": "iter/sec",
            "range": "stddev: 0.005414889714578555",
            "extra": "mean: 20.64637969811521 msec\nrounds: 53"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 182.3583266049387,
            "unit": "iter/sec",
            "range": "stddev: 0.0014729712209194743",
            "extra": "mean: 5.483709017391902 msec\nrounds: 115"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 119.06214781878275,
            "unit": "iter/sec",
            "range": "stddev: 0.001678118284458018",
            "extra": "mean: 8.39897497500246 msec\nrounds: 40"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 250.79319467467354,
            "unit": "iter/sec",
            "range": "stddev: 0.0014469994521834238",
            "extra": "mean: 3.9873490239525444 msec\nrounds: 334"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 306.35264898156817,
            "unit": "iter/sec",
            "range": "stddev: 0.001423986586434193",
            "extra": "mean: 3.264212022727329 msec\nrounds: 44"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4363.47724369856,
            "unit": "iter/sec",
            "range": "stddev: 0.0001810442884047275",
            "extra": "mean: 229.1750235306332 usec\nrounds: 255"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.596291669094592,
            "unit": "iter/sec",
            "range": "stddev: 0.007885057590843163",
            "extra": "mean: 73.54946660000508 msec\nrounds: 10"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.601061155249061,
            "unit": "iter/sec",
            "range": "stddev: 0.021477302061263668",
            "extra": "mean: 217.34116680000284 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.609516854420753,
            "unit": "iter/sec",
            "range": "stddev: 0.014942558207536734",
            "extra": "mean: 383.212700200005 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.694571689422014,
            "unit": "iter/sec",
            "range": "stddev: 0.008393772676008701",
            "extra": "mean: 68.05234076470951 msec\nrounds: 17"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 172.0858603287116,
            "unit": "iter/sec",
            "range": "stddev: 0.001433451804774963",
            "extra": "mean: 5.811052680852684 msec\nrounds: 94"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 149.06148874360537,
            "unit": "iter/sec",
            "range": "stddev: 0.0027129920695984034",
            "extra": "mean: 6.708640899998386 msec\nrounds: 220"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 195.07493815947473,
            "unit": "iter/sec",
            "range": "stddev: 0.0012997860501477584",
            "extra": "mean: 5.126235124998451 msec\nrounds: 56"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 64.7639643474911,
            "unit": "iter/sec",
            "range": "stddev: 0.0034226454079105836",
            "extra": "mean: 15.440685419356038 msec\nrounds: 31"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 53.64402724737231,
            "unit": "iter/sec",
            "range": "stddev: 0.004827625406149127",
            "extra": "mean: 18.641404296299992 msec\nrounds: 27"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 799.3718167345553,
            "unit": "iter/sec",
            "range": "stddev: 0.00042511459130124856",
            "extra": "mean: 1.250982307688822 msec\nrounds: 26"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 14.15792479428786,
            "unit": "iter/sec",
            "range": "stddev: 0.014730697132632298",
            "extra": "mean: 70.63182030769501 msec\nrounds: 13"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.430992040194659,
            "unit": "iter/sec",
            "range": "stddev: 0.013315139609783202",
            "extra": "mean: 155.49700477777785 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 67.51872417203056,
            "unit": "iter/sec",
            "range": "stddev: 0.0030196200943447384",
            "extra": "mean: 14.810706396822694 msec\nrounds: 63"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6701824699967024,
            "unit": "iter/sec",
            "range": "stddev: 0.11264247524980023",
            "extra": "mean: 1.49213094160001 sec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 31.606295519635943,
            "unit": "iter/sec",
            "range": "stddev: 0.005579530570775623",
            "extra": "mean: 31.639266277781054 msec\nrounds: 36"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 160.42914479654775,
            "unit": "iter/sec",
            "range": "stddev: 0.0019973963115964438",
            "extra": "mean: 6.233281373332602 msec\nrounds: 150"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 233.4879248164118,
            "unit": "iter/sec",
            "range": "stddev: 0.0030447659466878575",
            "extra": "mean: 4.282876730290381 msec\nrounds: 241"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d6523c77bdb1625269d1c0d06192011428acd272",
          "message": "feat(ugrid): add neighbour_lists, boundary_vertex_mask, aspect_ratios and laplacian_smooth to Mesh2d (#1833)\n\nFour topology operations that follow from a topology Mesh2d already\nholds, so downstream packages stop carrying a parallel triangle-mesh\ntype to get them.\n\n- neighbour_lists() gives the per-node 1-ring as a list of lists\n- boundary_vertex_mask() gives a boolean (n_node,) mask, True where a\n  node is an endpoint of an edge with a face on only one side\n- aspect_ratios() gives per-triangle circumradius / (2 * inradius):\n  equilateral scores 1.0, a degenerate triangle inf, and a face that is\n  not a triangle is refused by name\n- laplacian_smooth(n_iterations, relaxation, hold_boundary) relaxes\n  each interior node toward its 1-ring centroid and returns a new mesh,\n  sharing no array with the receiver\n\nThe numerics follow digital-rivers' interop.Mesh, whose tests are the\noracle: equilateral 1.0, the 3-4-5 right triangle 1.25, collinear inf.\n\nThe 1-ring and the boundary are read from graph.node_node_connectivity\nand graph.exterior_edges rather than derived a second time, so\nds.topology and ds.mesh cannot answer one question two ways -- on a mesh\ndeclaring an edge no face implies, a face-derived reading called that\nnode isolated while the graph family called it adjacent. Smoothing is\nvectorized over a padded ring table, takes the longitude centroid\ncircularly so a ring straddling the +/-180 seam does not collapse toward\nlongitude 0, carries every connectivity table forward as a detached\ncopy, and recomputes stored edge centres as the midpoints of their moved\nnodes, indexed by the edge table the result actually carries.\n\nVertical smoothing is deliberately absent. Mesh2d holds no vertical\ncoordinate, and Mesh3d is not an alternative home: it models polyhedral\ncells with no faces, so a triangle quality measure does not apply to it.\nA triangle surface carrying a per-node elevation is a type this package\ndoes not have, and adding one is a separate design question.\n\nCloses #1829\nRefs serapeum-org/digital-rivers#109",
          "timestamp": "2026-12-16T17:29:40Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/d6523c77bdb1625269d1c0d06192011428acd272"
        },
        "date": 1797451423030,
        "tool": "pytest",
        "benches": [
          {
            "name": "benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 6032.064524705857,
            "unit": "iter/sec",
            "range": "stddev: 0.00008490815771463701",
            "extra": "mean: 165.78072000129396 usec\nrounds: 50"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 30.560315562394432,
            "unit": "iter/sec",
            "range": "stddev: 0.00381058478517468",
            "extra": "mean: 32.7221752000014 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_apply",
            "value": 25.088594129379917,
            "unit": "iter/sec",
            "range": "stddev: 0.0066387483543253415",
            "extra": "mean: 39.858749950000316 msec\nrounds: 20"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.97809115246221,
            "unit": "iter/sec",
            "range": "stddev: 0.013354082723860005",
            "extra": "mean: 335.7855581999985 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_collection.py::test_merge",
            "value": 4.994725155673377,
            "unit": "iter/sec",
            "range": "stddev: 0.009529706072351705",
            "extra": "mean: 200.21121660000176 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 122.37945676718688,
            "unit": "iter/sec",
            "range": "stddev: 0.0022564165685225184",
            "extra": "mean: 8.171306086955322 msec\nrounds: 23"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.0505975723282877,
            "unit": "iter/sec",
            "range": "stddev: 0.16438276838801535",
            "extra": "mean: 487.6627250000013 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.7360300106595465,
            "unit": "iter/sec",
            "range": "stddev: 0.09741702954139539",
            "extra": "mean: 365.4930669999999 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.710825102532771,
            "unit": "iter/sec",
            "range": "stddev: 0.02384933750327771",
            "extra": "mean: 368.8913752000019 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 16.779571462385583,
            "unit": "iter/sec",
            "range": "stddev: 0.0367213810378347",
            "extra": "mean: 59.59627766666623 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 9.557715382590851,
            "unit": "iter/sec",
            "range": "stddev: 0.015334044363791259",
            "extra": "mean: 104.62751399999586 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.5877875484183153,
            "unit": "iter/sec",
            "range": "stddev: 0.12317965866575073",
            "extra": "mean: 386.43048599998525 msec\nrounds: 3"
          },
          {
            "name": "benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.718871260971314,
            "unit": "iter/sec",
            "range": "stddev: 0.014112648924390033",
            "extra": "mean: 114.69374533333759 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 78.27053024424521,
            "unit": "iter/sec",
            "range": "stddev: 0.0033415107818465205",
            "extra": "mean: 12.776200657890962 msec\nrounds: 38"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 42.07219165385941,
            "unit": "iter/sec",
            "range": "stddev: 0.0028359007785275325",
            "extra": "mean: 23.768669058823964 msec\nrounds: 34"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_isel",
            "value": 69.50307285513449,
            "unit": "iter/sec",
            "range": "stddev: 0.003876997609080679",
            "extra": "mean: 14.387853067796064 msec\nrounds: 59"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_sel",
            "value": 44.15509526412608,
            "unit": "iter/sec",
            "range": "stddev: 0.010463991037842967",
            "extra": "mean: 22.647442928573014 msec\nrounds: 70"
          },
          {
            "name": "benchmarks/test_bench_netcdf.py::test_subset",
            "value": 207.13845472025002,
            "unit": "iter/sec",
            "range": "stddev: 0.0018418465004442597",
            "extra": "mean: 4.827688810127245 msec\nrounds: 79"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 100.39298739303587,
            "unit": "iter/sec",
            "range": "stddev: 0.002464456839222944",
            "extra": "mean: 9.960855095237147 msec\nrounds: 21"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 220.14601756543397,
            "unit": "iter/sec",
            "range": "stddev: 0.0050941177585385865",
            "extra": "mean: 4.542439654638631 msec\nrounds: 194"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 131.73964720359575,
            "unit": "iter/sec",
            "range": "stddev: 0.012485199662712948",
            "extra": "mean: 7.590729300000021 msec\nrounds: 10"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 3071.106250122302,
            "unit": "iter/sec",
            "range": "stddev: 0.0005934030341500983",
            "extra": "mean: 325.615566039168 usec\nrounds: 265"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 12.870128633074533,
            "unit": "iter/sec",
            "range": "stddev: 0.010858941803370476",
            "extra": "mean: 77.69930111111181 msec\nrounds: 9"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 3.054933897722163,
            "unit": "iter/sec",
            "range": "stddev: 0.06700327792540799",
            "extra": "mean: 327.33932500000265 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 1.9923580135790921,
            "unit": "iter/sec",
            "range": "stddev: 0.04630237508401405",
            "extra": "mean: 501.91782460000246 msec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.747686078836685,
            "unit": "iter/sec",
            "range": "stddev: 0.007686843915552816",
            "extra": "mean: 67.80724750000111 msec\nrounds: 16"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 191.99146021981636,
            "unit": "iter/sec",
            "range": "stddev: 0.0012279690129341487",
            "extra": "mean: 5.208565000000897 msec\nrounds: 168"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 184.15283915934094,
            "unit": "iter/sec",
            "range": "stddev: 0.0012246057496008193",
            "extra": "mean: 5.430271966291736 msec\nrounds: 178"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 176.25089149898787,
            "unit": "iter/sec",
            "range": "stddev: 0.0015432068917474466",
            "extra": "mean: 5.6737301666683635 msec\nrounds: 42"
          },
          {
            "name": "benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 70.05007513859395,
            "unit": "iter/sec",
            "range": "stddev: 0.0017056684359449518",
            "extra": "mean: 14.275502175001265 msec\nrounds: 40"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 58.351258817938096,
            "unit": "iter/sec",
            "range": "stddev: 0.00727738193216121",
            "extra": "mean: 17.137590863636763 msec\nrounds: 22"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1356.3373311686723,
            "unit": "iter/sec",
            "range": "stddev: 0.00020109388781677572",
            "extra": "mean: 737.2797142863874 usec\nrounds: 42"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 17.34170788762605,
            "unit": "iter/sec",
            "range": "stddev: 0.0012918492083167229",
            "extra": "mean: 57.66444726666956 msec\nrounds: 15"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.060889753605116,
            "unit": "iter/sec",
            "range": "stddev: 0.0036721444926439096",
            "extra": "mean: 110.36443739999413 msec\nrounds: 10"
          },
          {
            "name": "benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 82.76132659648859,
            "unit": "iter/sec",
            "range": "stddev: 0.0015730498364917179",
            "extra": "mean: 12.082938265061935 msec\nrounds: 83"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.5857027126938973,
            "unit": "iter/sec",
            "range": "stddev: 0.38564737689925005",
            "extra": "mean: 1.7073508084000024 sec\nrounds: 5"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_contour",
            "value": 30.451430947617254,
            "unit": "iter/sec",
            "range": "stddev: 0.00680105783170851",
            "extra": "mean: 32.83917927273127 msec\nrounds: 33"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 197.86103371492223,
            "unit": "iter/sec",
            "range": "stddev: 0.0009748353171879849",
            "extra": "mean: 5.054052236686472 msec\nrounds: 169"
          },
          {
            "name": "benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 335.63020081400083,
            "unit": "iter/sec",
            "range": "stddev: 0.0007432413976949556",
            "extra": "mean: 2.979469659091194 msec\nrounds: 220"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4",
          "message": "refactor(ugrid)!: give MeshDataset the raster bounding-box surface and make it a SpatialObject (#1867)\n\nMeasuring it found a larger consequence than the issue recorded.\n`pyramids.base.protocols.SpatialObject` is the contract Dataset and\nFeatureCollection both satisfy so callers can write utilities taking either,\nand its members are exactly epsg, plot, read_file, top_left_corner and\ntotal_bounds. MeshDataset carried two of the five, so\n`isinstance(mesh, SpatialObject)` was False while NetCDFBase was True.\n\nThe mesh now follows the shape Dataset already settled on -- one private box\nhelper, with total_bounds, top_left_corner and bounds all derived from it so\nthe three cannot drift:\n\n- total_bounds returns the canonical `[minx, miny, maxx, maxy]` ndarray\n- top_left_corner returns the NW corner `[minx, maxy]`\n- plot is a flat facade over glyph.plot, as Dataset keeps one over its own\n  engine, because a runtime_checkable protocol resolves attributes on the\n  object itself\n- bounds returns a one-row GeoDataFrame whose polygon carries the mesh CRS\n- time_values is renamed time_stamp, the old name kept as a deprecated alias\n\nEvery consumer was enumerated and migrated rather than left to break, several\noutside the ugrid tree: cli_ugrid.py built `pyramids mesh info --json` with\n`[float(v) for v in bounds]`, and iterating a GeoDataFrame yields column\nnames, so that raised ValueError on every invocation; four example notebooks\nthe nbval CI step executes on every matrix leg; tests under tests/netcdf/ugrid,\ntests/cli and tests/netcdf/samples; engines/glyph.py, engines/selection.py and\nthe summary line. Mesh2d.bounds and raster Dataset.bounds receivers are\ndeliberately untouched -- several notebooks and tests bind `mesh = ds.mesh`,\na Mesh2d, whose tuple is unchanged.\n\nThe parity guard gains the sweep #1855 asked for by name: it compared\nparameter names, and a property has none, so a shared name could return\nincompatible types with nothing failing. PROPERTY_RETURN_DIVERGENCE records\nthe thirteen shared properties that legitimately differ -- ten parallel engine\nand metadata types, three real and belonging to the other class -- and the\nsweep fails if MeshDataset.bounds is annotated back to tuple. The rename also\nturned a naming divergence into a semantic one, since the two classes'\ntime_stamp return different element types; that is pinned rather than aligned,\nbecause #1381 made the mesh's decoded objects deliberate.\n\nDocs carry both breaks: a docs/migration.md entry under netcdf -> unreleased\nwith before/after snippets, and the UGRID reference pages, whose decoded-dates\nadmonition was written entirely around the old name.\n\nBREAKING CHANGE: MeshDataset.bounds now returns a geopandas.GeoDataFrame with\na single polygon instead of an (xmin, ymin, xmax, ymax) tuple, matching\nDataset.bounds and the geopandas convention. Callers wanting the four numbers\nshould use MeshDataset.total_bounds, which returns them as a NumPy array and\nis the SpatialObject member. Mesh2d.bounds is unchanged. Separately,\nMeshDataset.time_values is deprecated in favour of MeshDataset.time_stamp,\nwhich matches NetCDFBase.time_stamp; the old name still returns the same value\nbut emits a DeprecationWarning. Note that NetCDFBase.get_time_values is\nunrelated -- it returns the raw, undecoded offsets, which is why the mesh's\nuse of that word for the parsed stamps was the collision this removes.\n\nCloses #1855",
          "timestamp": "2026-12-21T14:55:21Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/084d3a51fc2c5e88ea7b89de69f0c9cb5e9953d4"
        },
        "date": 1797876515586,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 3462.211348019214,
            "unit": "iter/sec",
            "range": "stddev: 0.00031517734862027255",
            "extra": "mean: 288.83274285728277 usec\nrounds: 70"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 32.20920522980775,
            "unit": "iter/sec",
            "range": "stddev: 0.002020146504718614",
            "extra": "mean: 31.047025000000872 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 27.42356382212329,
            "unit": "iter/sec",
            "range": "stddev: 0.007126482099262966",
            "extra": "mean: 36.46499070967847 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.8233336384886476,
            "unit": "iter/sec",
            "range": "stddev: 0.025102569337754996",
            "extra": "mean: 354.1912249999996 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.181732638949397,
            "unit": "iter/sec",
            "range": "stddev: 0.005742447608818925",
            "extra": "mean: 192.9856419999993 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 101.40018330448946,
            "unit": "iter/sec",
            "range": "stddev: 0.0019979498672111624",
            "extra": "mean: 9.861915111111296 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.459943105629018,
            "unit": "iter/sec",
            "range": "stddev: 0.1156910258545345",
            "extra": "mean: 406.5134667999956 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.9943357641528996,
            "unit": "iter/sec",
            "range": "stddev: 0.05893070987417134",
            "extra": "mean: 333.96388339999703 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.301513011523743,
            "unit": "iter/sec",
            "range": "stddev: 0.031035683095756578",
            "extra": "mean: 434.4967831999952 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 25.284876059564457,
            "unit": "iter/sec",
            "range": "stddev: 0.021288300068744197",
            "extra": "mean: 39.54933366666561 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.218785215670652,
            "unit": "iter/sec",
            "range": "stddev: 0.01687088996677644",
            "extra": "mean: 75.64991666666288 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.2709972125652493,
            "unit": "iter/sec",
            "range": "stddev: 0.07711513423312036",
            "extra": "mean: 305.7171666666629 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.630949756218962,
            "unit": "iter/sec",
            "range": "stddev: 0.007178769782445686",
            "extra": "mean: 115.8621041999993 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 48.711385111210205,
            "unit": "iter/sec",
            "range": "stddev: 0.006796472295807124",
            "extra": "mean: 20.529081604166183 msec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 31.3348242594632,
            "unit": "iter/sec",
            "range": "stddev: 0.004208309126338224",
            "extra": "mean: 31.913375090910147 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 57.81560125803242,
            "unit": "iter/sec",
            "range": "stddev: 0.0022656068417312813",
            "extra": "mean: 17.296369461539904 msec\nrounds: 52"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 52.92620402434611,
            "unit": "iter/sec",
            "range": "stddev: 0.0021734495228963786",
            "extra": "mean: 18.89423242105175 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 224.94884941200706,
            "unit": "iter/sec",
            "range": "stddev: 0.0007132784313642972",
            "extra": "mean: 4.445455056177865 msec\nrounds: 89"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 128.382788953626,
            "unit": "iter/sec",
            "range": "stddev: 0.0012524341581462873",
            "extra": "mean: 7.78920607778054 msec\nrounds: 90"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 403.59038530798927,
            "unit": "iter/sec",
            "range": "stddev: 0.0006429963259055038",
            "extra": "mean: 2.477759719763583 msec\nrounds: 339"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 415.03495082111186,
            "unit": "iter/sec",
            "range": "stddev: 0.0006696701529266969",
            "extra": "mean: 2.4094356343281063 msec\nrounds: 134"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6548.913197276201,
            "unit": "iter/sec",
            "range": "stddev: 0.00006736503615678877",
            "extra": "mean: 152.69709184967 usec\nrounds: 773"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.774348051693703,
            "unit": "iter/sec",
            "range": "stddev: 0.004634304731103131",
            "extra": "mean: 72.5987172857186 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.23089459492546,
            "unit": "iter/sec",
            "range": "stddev: 0.016374788065273566",
            "extra": "mean: 191.17188883333824 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.0210680975141475,
            "unit": "iter/sec",
            "range": "stddev: 0.027922653284773943",
            "extra": "mean: 331.0087583999973 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.729203600469223,
            "unit": "iter/sec",
            "range": "stddev: 0.013250644337519392",
            "extra": "mean: 67.8923332941194 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 190.0469698327566,
            "unit": "iter/sec",
            "range": "stddev: 0.0007429202501663851",
            "extra": "mean: 5.2618571129022 msec\nrounds: 186"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 208.0245145932382,
            "unit": "iter/sec",
            "range": "stddev: 0.0005227697664133102",
            "extra": "mean: 4.807125746479231 msec\nrounds: 213"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 169.50046834377895,
            "unit": "iter/sec",
            "range": "stddev: 0.0025825240748617723",
            "extra": "mean: 5.899688713377542 msec\nrounds: 157"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 62.33018201841296,
            "unit": "iter/sec",
            "range": "stddev: 0.001415543258690441",
            "extra": "mean: 16.043591846155525 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 62.74601871514873,
            "unit": "iter/sec",
            "range": "stddev: 0.004441109941529599",
            "extra": "mean: 15.93726614814799 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 951.6725579597475,
            "unit": "iter/sec",
            "range": "stddev: 0.000775590064201178",
            "extra": "mean: 1.0507815862042504 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 12.578723564063763,
            "unit": "iter/sec",
            "range": "stddev: 0.024460890694922063",
            "extra": "mean: 79.49932240000142 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.952582949746583,
            "unit": "iter/sec",
            "range": "stddev: 0.015129224037791121",
            "extra": "mean: 143.83143749999405 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 65.31217895079642,
            "unit": "iter/sec",
            "range": "stddev: 0.003911780144478011",
            "extra": "mean: 15.311080047618068 msec\nrounds: 63"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.840989002131326,
            "unit": "iter/sec",
            "range": "stddev: 0.07485992526666263",
            "extra": "mean: 1.189076191800001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 29.525905534662737,
            "unit": "iter/sec",
            "range": "stddev: 0.007310017144712479",
            "extra": "mean: 33.86856327999908 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 150.9845972325058,
            "unit": "iter/sec",
            "range": "stddev: 0.0020524570434466488",
            "extra": "mean: 6.623192155555241 msec\nrounds: 90"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 270.57891506967536,
            "unit": "iter/sec",
            "range": "stddev: 0.0013670181723902982",
            "extra": "mean: 3.6957794724784647 msec\nrounds: 218"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "175389f4d3a5f9afc70b13e8cb300c045348cd23",
          "message": "feat(netcdf): expose 2-D curvilinear coordinates publicly (#1878)\n\nAdd `curvilinear_coords()`, which returns the 2-D `(lon, lat)` arrays\nof a curvilinear variable, cell for cell with `read_array()`. It returns\n`None` on a regular grid and raises `ValueError` on a container. `lon`\nand `lat` stay 1-D, so existing callers are unaffected.\n\nThe arrays are the pair `crop` and `plot` already resolve, so a\ndownstream package no longer needs private helpers to drape a\ncurvilinear field.\n\nFixes in the shared coordinate handling:\n\n- Unpack 2-D coordinates stored as scaled integers. They were read as\n  stored counts, so a crop box never overlapped the grid and plots were\n  drawn on the counts. Fill values in packed coordinates become `NaN`.\n- Draw a cell with a missing coordinate as a blank instead of failing\n  the whole plot. Gaps are filled before the longitude is unwrapped, so\n  a gap beside the 0/360 seam does not shift the rest of its row.\n- Attribute the deprecation warning for model-specific coordinate names\n  to the caller's line instead of a fixed stack depth.\n\nCloses #1857",
          "timestamp": "2026-12-22T17:14:26Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/175389f4d3a5f9afc70b13e8cb300c045348cd23"
        },
        "date": 1797978573012,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 6974.963636251242,
            "unit": "iter/sec",
            "range": "stddev: 0.00005528945276499822",
            "extra": "mean: 143.36992307782972 usec\nrounds: 91"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 40.7509862329557,
            "unit": "iter/sec",
            "range": "stddev: 0.0011509670861530206",
            "extra": "mean: 24.539283400000045 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 34.573720257274424,
            "unit": "iter/sec",
            "range": "stddev: 0.0040787709182332505",
            "extra": "mean: 28.92370252777749 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0231159550479254,
            "unit": "iter/sec",
            "range": "stddev: 0.02468464936107486",
            "extra": "mean: 330.78453319999994 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.47806578297159,
            "unit": "iter/sec",
            "range": "stddev: 0.006281406775231011",
            "extra": "mean: 182.54618320000304 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 140.597650242062,
            "unit": "iter/sec",
            "range": "stddev: 0.0004392081216557072",
            "extra": "mean: 7.112494400001247 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.321688786058957,
            "unit": "iter/sec",
            "range": "stddev: 0.16973151236577844",
            "extra": "mean: 430.72095020000063 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.386469007485667,
            "unit": "iter/sec",
            "range": "stddev: 0.10867858293051254",
            "extra": "mean: 419.02911660000086 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.4434399639766236,
            "unit": "iter/sec",
            "range": "stddev: 0.02670369859407343",
            "extra": "mean: 409.2590833999992 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 23.77161035497084,
            "unit": "iter/sec",
            "range": "stddev: 0.021483878936148636",
            "extra": "mean: 42.06698599999944 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 17.08351214550615,
            "unit": "iter/sec",
            "range": "stddev: 0.01379099154923301",
            "extra": "mean: 58.535972666665735 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.194526996642032,
            "unit": "iter/sec",
            "range": "stddev: 0.0950029752471189",
            "extra": "mean: 313.0353886666673 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.297841812018245,
            "unit": "iter/sec",
            "range": "stddev: 0.01678347039625395",
            "extra": "mean: 120.5132638888876 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 69.43405299907593,
            "unit": "iter/sec",
            "range": "stddev: 0.008781202914718783",
            "extra": "mean: 14.402155092592803 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 38.68434202575487,
            "unit": "iter/sec",
            "range": "stddev: 0.0048522784388033546",
            "extra": "mean: 25.85025226315676 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 61.91659011494733,
            "unit": "iter/sec",
            "range": "stddev: 0.011675049385428763",
            "extra": "mean: 16.15076021052699 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 50.121893939972004,
            "unit": "iter/sec",
            "range": "stddev: 0.005348384370677025",
            "extra": "mean: 19.951360999998126 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 194.16627720624385,
            "unit": "iter/sec",
            "range": "stddev: 0.0034309346168822246",
            "extra": "mean: 5.150224922620305 msec\nrounds: 168"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 124.94170579579364,
            "unit": "iter/sec",
            "range": "stddev: 0.0015820790551725119",
            "extra": "mean: 8.003732569766681 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 358.54199248401824,
            "unit": "iter/sec",
            "range": "stddev: 0.0010060720796901453",
            "extra": "mean: 2.7890735840225864 msec\nrounds: 363"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 487.89382125527015,
            "unit": "iter/sec",
            "range": "stddev: 0.0008865755910722805",
            "extra": "mean: 2.0496262843156434 msec\nrounds: 102"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6676.266198914247,
            "unit": "iter/sec",
            "range": "stddev: 0.00010231519580759716",
            "extra": "mean: 149.7843210869316 usec\nrounds: 1252"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.675570969960368,
            "unit": "iter/sec",
            "range": "stddev: 0.010363951231338138",
            "extra": "mean: 73.12308949999898 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.400560100728785,
            "unit": "iter/sec",
            "range": "stddev: 0.005296059189923592",
            "extra": "mean: 185.16597933333875 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.1296671180458207,
            "unit": "iter/sec",
            "range": "stddev: 0.028470164204068053",
            "extra": "mean: 319.5227998000007 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 16.6458933316067,
            "unit": "iter/sec",
            "range": "stddev: 0.007361490782719141",
            "extra": "mean: 60.0748773333319 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 232.402224026764,
            "unit": "iter/sec",
            "range": "stddev: 0.000645819513751084",
            "extra": "mean: 4.302884811828814 msec\nrounds: 186"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 209.05247075839122,
            "unit": "iter/sec",
            "range": "stddev: 0.0011013632352192136",
            "extra": "mean: 4.7834880705893825 msec\nrounds: 255"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 192.883085805848,
            "unit": "iter/sec",
            "range": "stddev: 0.0013603101829935647",
            "extra": "mean: 5.184487773109243 msec\nrounds: 119"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 64.02303239842233,
            "unit": "iter/sec",
            "range": "stddev: 0.0021580799109053982",
            "extra": "mean: 15.619378878789913 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 70.33397343756039,
            "unit": "iter/sec",
            "range": "stddev: 0.0033188423498440715",
            "extra": "mean: 14.217880081633082 msec\nrounds: 49"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1291.473680559005,
            "unit": "iter/sec",
            "range": "stddev: 0.0001885299049417667",
            "extra": "mean: 774.3092368457383 usec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 16.025322513292025,
            "unit": "iter/sec",
            "range": "stddev: 0.006286107424465362",
            "extra": "mean: 62.40124023529394 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.844727224215891,
            "unit": "iter/sec",
            "range": "stddev: 0.01339312300281216",
            "extra": "mean: 127.47415829999795 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 85.57543320844275,
            "unit": "iter/sec",
            "range": "stddev: 0.0009569090779808161",
            "extra": "mean: 11.685596701149288 msec\nrounds: 87"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.9102163295221561,
            "unit": "iter/sec",
            "range": "stddev: 0.10940963500843619",
            "extra": "mean: 1.0986399250000034 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 40.8910193035085,
            "unit": "iter/sec",
            "range": "stddev: 0.004495538571249471",
            "extra": "mean: 24.45524755882519 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 189.88268905309735,
            "unit": "iter/sec",
            "range": "stddev: 0.0022138713464576014",
            "extra": "mean: 5.266409513088197 msec\nrounds: 191"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 317.07103573637704,
            "unit": "iter/sec",
            "range": "stddev: 0.0013827579432132626",
            "extra": "mean: 3.153867390244475 msec\nrounds: 328"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797982219251,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5977.043067801874,
            "unit": "iter/sec",
            "range": "stddev: 0.00008443813794212924",
            "extra": "mean: 167.30680850987434 usec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 28.14618665499828,
            "unit": "iter/sec",
            "range": "stddev: 0.0032028943904047883",
            "extra": "mean: 35.5287915999952 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 27.326650828596723,
            "unit": "iter/sec",
            "range": "stddev: 0.005683439151592305",
            "extra": "mean: 36.59431249999808 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.6945280275511805,
            "unit": "iter/sec",
            "range": "stddev: 0.03362572691693376",
            "extra": "mean: 371.1225082000027 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.772096405486848,
            "unit": "iter/sec",
            "range": "stddev: 0.008828964359144905",
            "extra": "mean: 209.55150840000272 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 96.35947423959001,
            "unit": "iter/sec",
            "range": "stddev: 0.002647026759871409",
            "extra": "mean: 10.377806727271894 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.7924036860644343,
            "unit": "iter/sec",
            "range": "stddev: 0.11555036315860182",
            "extra": "mean: 557.9100331999939 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.910909433602549,
            "unit": "iter/sec",
            "range": "stddev: 0.061015005922705",
            "extra": "mean: 343.5352499999965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.0365788924734103,
            "unit": "iter/sec",
            "range": "stddev: 0.02699724130376637",
            "extra": "mean: 491.01952479999795 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 19.05652721788545,
            "unit": "iter/sec",
            "range": "stddev: 0.030638760365867785",
            "extra": "mean: 52.475458333323864 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.905221703063733,
            "unit": "iter/sec",
            "range": "stddev: 0.015757153207616986",
            "extra": "mean: 77.48801399999176 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 1.8460998355209919,
            "unit": "iter/sec",
            "range": "stddev: 0.35553046018755174",
            "extra": "mean: 541.6825140000014 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.354945678953142,
            "unit": "iter/sec",
            "range": "stddev: 0.00692201171779864",
            "extra": "mean: 119.68958727273234 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 65.65618337413308,
            "unit": "iter/sec",
            "range": "stddev: 0.0035722062215582983",
            "extra": "mean: 15.230857911761825 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 28.53082563235929,
            "unit": "iter/sec",
            "range": "stddev: 0.008473138429263687",
            "extra": "mean: 35.04980938461918 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 50.46573081285455,
            "unit": "iter/sec",
            "range": "stddev: 0.0038680114559334184",
            "extra": "mean: 19.815426902433394 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 33.97292671424475,
            "unit": "iter/sec",
            "range": "stddev: 0.010220671632295087",
            "extra": "mean: 29.435203166664554 msec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 167.9000925003396,
            "unit": "iter/sec",
            "range": "stddev: 0.0024168472112659064",
            "extra": "mean: 5.95592286524784 msec\nrounds: 141"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 120.59128847686405,
            "unit": "iter/sec",
            "range": "stddev: 0.0015885004069424212",
            "extra": "mean: 8.29247296907234 msec\nrounds: 97"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 359.9793567266332,
            "unit": "iter/sec",
            "range": "stddev: 0.0007035347827437105",
            "extra": "mean: 2.7779370714287808 msec\nrounds: 476"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 377.74434731023956,
            "unit": "iter/sec",
            "range": "stddev: 0.0010222299709718306",
            "extra": "mean: 2.6472930888856028 msec\nrounds: 90"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 5397.629786377857,
            "unit": "iter/sec",
            "range": "stddev: 0.0001483146634441224",
            "extra": "mean: 185.26650392432003 usec\nrounds: 637"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 12.88050831543474,
            "unit": "iter/sec",
            "range": "stddev: 0.006715654038707013",
            "extra": "mean: 77.63668758333846 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.968489261446863,
            "unit": "iter/sec",
            "range": "stddev: 0.014493209206958742",
            "extra": "mean: 201.26842333333173 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.8147128035347637,
            "unit": "iter/sec",
            "range": "stddev: 0.013491325104414784",
            "extra": "mean: 355.2760333999913 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 16.09064512606993,
            "unit": "iter/sec",
            "range": "stddev: 0.011628813690786327",
            "extra": "mean: 62.14791216666685 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 192.58347737050272,
            "unit": "iter/sec",
            "range": "stddev: 0.0009048394600298827",
            "extra": "mean: 5.1925534508661135 msec\nrounds: 173"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 183.94396637450103,
            "unit": "iter/sec",
            "range": "stddev: 0.001472952145046387",
            "extra": "mean: 5.43643817032872 msec\nrounds: 182"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 172.7062080942159,
            "unit": "iter/sec",
            "range": "stddev: 0.0014543394861020718",
            "extra": "mean: 5.79017981481287 msec\nrounds: 108"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 52.23296236735763,
            "unit": "iter/sec",
            "range": "stddev: 0.009019456147447107",
            "extra": "mean: 19.144998764706063 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 55.38889771749027,
            "unit": "iter/sec",
            "range": "stddev: 0.0024409445119581642",
            "extra": "mean: 18.054159609755654 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1118.5790519213488,
            "unit": "iter/sec",
            "range": "stddev: 0.00017689818962739618",
            "extra": "mean: 893.9913529422269 usec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 12.927085756059592,
            "unit": "iter/sec",
            "range": "stddev: 0.012553444849846449",
            "extra": "mean: 77.3569556874989 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.296570848162613,
            "unit": "iter/sec",
            "range": "stddev: 0.0223886188510079",
            "extra": "mean: 158.8166041666644 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 63.44511014623756,
            "unit": "iter/sec",
            "range": "stddev: 0.0026568311620648825",
            "extra": "mean: 15.761655984126339 msec\nrounds: 63"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6759488336328658,
            "unit": "iter/sec",
            "range": "stddev: 0.17910411452176003",
            "extra": "mean: 1.4794019166000054 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 32.89934224498548,
            "unit": "iter/sec",
            "range": "stddev: 0.0075186558163658854",
            "extra": "mean: 30.39574446666696 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 176.3900391505553,
            "unit": "iter/sec",
            "range": "stddev: 0.0016243366405816384",
            "extra": "mean: 5.669254368419656 msec\nrounds: 171"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 293.0025037996781,
            "unit": "iter/sec",
            "range": "stddev: 0.0009692017754595564",
            "extra": "mean: 3.4129401183673385 msec\nrounds: 245"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797985206094,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4141.12554287885,
            "unit": "iter/sec",
            "range": "stddev: 0.00012001307073274731",
            "extra": "mean: 241.48024242337135 usec\nrounds: 99"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 52.48342817386971,
            "unit": "iter/sec",
            "range": "stddev: 0.000378421507435565",
            "extra": "mean: 19.05363339999724 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 39.70019480028159,
            "unit": "iter/sec",
            "range": "stddev: 0.004995259691139352",
            "extra": "mean: 25.188793279999402 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.173067510660352,
            "unit": "iter/sec",
            "range": "stddev: 0.021371810877178068",
            "extra": "mean: 315.1524499999965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.9989056003088805,
            "unit": "iter/sec",
            "range": "stddev: 0.12585671412132343",
            "extra": "mean: 200.04378557142795 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 164.05112870186733,
            "unit": "iter/sec",
            "range": "stddev: 0.0007555510429514595",
            "extra": "mean: 6.09566059016464 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.200356219617513,
            "unit": "iter/sec",
            "range": "stddev: 0.06854224386485226",
            "extra": "mean: 312.46521679999546 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.016150815562123,
            "unit": "iter/sec",
            "range": "stddev: 0.06973619082642393",
            "extra": "mean: 248.99463339999954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.5611453146803136,
            "unit": "iter/sec",
            "range": "stddev: 0.05081803307607029",
            "extra": "mean: 390.45031700000266 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 22.323442664179996,
            "unit": "iter/sec",
            "range": "stddev: 0.02792086352310677",
            "extra": "mean: 44.795957999999324 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 15.95833809867157,
            "unit": "iter/sec",
            "range": "stddev: 0.012111097867489368",
            "extra": "mean: 62.66316666666209 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 4.070449759678828,
            "unit": "iter/sec",
            "range": "stddev: 0.06087093743391525",
            "extra": "mean: 245.6730973333284 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 11.017133533920068,
            "unit": "iter/sec",
            "range": "stddev: 0.012902564488952965",
            "extra": "mean: 90.76771166666475 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 86.74960902649032,
            "unit": "iter/sec",
            "range": "stddev: 0.0014705365361823571",
            "extra": "mean: 11.527429474577051 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 43.4917491422147,
            "unit": "iter/sec",
            "range": "stddev: 0.006496936404696244",
            "extra": "mean: 22.9928669166668 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 78.83263773473577,
            "unit": "iter/sec",
            "range": "stddev: 0.003009748592067124",
            "extra": "mean: 12.685101358207797 msec\nrounds: 67"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 66.56158903200891,
            "unit": "iter/sec",
            "range": "stddev: 0.0016993603528250676",
            "extra": "mean: 15.023679791044476 msec\nrounds: 67"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 213.60227530807637,
            "unit": "iter/sec",
            "range": "stddev: 0.001876567076059382",
            "extra": "mean: 4.681598070796344 msec\nrounds: 226"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 136.91285912653373,
            "unit": "iter/sec",
            "range": "stddev: 0.0020677758482013794",
            "extra": "mean: 7.303915836538102 msec\nrounds: 104"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 420.548314642658,
            "unit": "iter/sec",
            "range": "stddev: 0.001402801084791501",
            "extra": "mean: 2.3778480740071566 msec\nrounds: 554"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 450.1007769610187,
            "unit": "iter/sec",
            "range": "stddev: 0.0007875086220798667",
            "extra": "mean: 2.221724669643496 msec\nrounds: 112"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6770.997640319522,
            "unit": "iter/sec",
            "range": "stddev: 0.00008723559506326441",
            "extra": "mean: 147.6887237480724 usec\nrounds: 619"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 12.479612141641576,
            "unit": "iter/sec",
            "range": "stddev: 0.009959435893673044",
            "extra": "mean: 80.13069546153855 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.437405270205145,
            "unit": "iter/sec",
            "range": "stddev: 0.016866602733575133",
            "extra": "mean: 183.91124999999704 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.295327586518409,
            "unit": "iter/sec",
            "range": "stddev: 0.017011178610997053",
            "extra": "mean: 303.45996679999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 17.481183118781754,
            "unit": "iter/sec",
            "range": "stddev: 0.005011162577050105",
            "extra": "mean: 57.20436615789475 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 244.43569456670986,
            "unit": "iter/sec",
            "range": "stddev: 0.0005537581883646166",
            "extra": "mean: 4.091055530055109 msec\nrounds: 183"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 240.78257507556881,
            "unit": "iter/sec",
            "range": "stddev: 0.00021683686684305684",
            "extra": "mean: 4.153124451327732 msec\nrounds: 226"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 226.8299224209277,
            "unit": "iter/sec",
            "range": "stddev: 0.00019966795198981226",
            "extra": "mean: 4.40858943708627 msec\nrounds: 151"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 73.26904446858909,
            "unit": "iter/sec",
            "range": "stddev: 0.0009201023354312012",
            "extra": "mean: 13.64832866666777 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 74.67960538000915,
            "unit": "iter/sec",
            "range": "stddev: 0.004000539042141139",
            "extra": "mean: 13.390536745761759 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1618.9211408347535,
            "unit": "iter/sec",
            "range": "stddev: 0.00005504714514250683",
            "extra": "mean: 617.6953124995184 usec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 17.524640481805537,
            "unit": "iter/sec",
            "range": "stddev: 0.0036519414606673677",
            "extra": "mean: 57.062511555556405 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.08502829703151,
            "unit": "iter/sec",
            "range": "stddev: 0.0103087092580214",
            "extra": "mean: 110.0712036666683 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 57.707233890300195,
            "unit": "iter/sec",
            "range": "stddev: 0.006485790209989166",
            "extra": "mean: 17.32885000000124 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0479060558541906,
            "unit": "iter/sec",
            "range": "stddev: 0.12399631055746248",
            "extra": "mean: 954.2840165999991 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 48.047009785720924,
            "unit": "iter/sec",
            "range": "stddev: 0.0028554466226953295",
            "extra": "mean: 20.81294974359028 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 218.73097354952264,
            "unit": "iter/sec",
            "range": "stddev: 0.0006984785786125803",
            "extra": "mean: 4.571826220000759 msec\nrounds: 200"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 381.5119751503957,
            "unit": "iter/sec",
            "range": "stddev: 0.0007428952633541324",
            "extra": "mean: 2.6211497020658143 msec\nrounds: 339"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797986837479,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5247.747290401344,
            "unit": "iter/sec",
            "range": "stddev: 0.0001559913909944795",
            "extra": "mean: 190.55795652147737 usec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 41.85917491916302,
            "unit": "iter/sec",
            "range": "stddev: 0.001995292882269542",
            "extra": "mean: 23.88962519999893 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 33.62409293223137,
            "unit": "iter/sec",
            "range": "stddev: 0.006324525842719366",
            "extra": "mean: 29.74057923333362 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.145807467691651,
            "unit": "iter/sec",
            "range": "stddev: 0.005437612779258062",
            "extra": "mean: 317.8834084000016 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.856454162116919,
            "unit": "iter/sec",
            "range": "stddev: 0.008024586381148197",
            "extra": "mean: 170.75178466666804 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 140.75948573358627,
            "unit": "iter/sec",
            "range": "stddev: 0.0004251383310211613",
            "extra": "mean: 7.10431694736856 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.034095340552629,
            "unit": "iter/sec",
            "range": "stddev: 0.07707779686130661",
            "extra": "mean: 329.5875336000023 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.203237746611234,
            "unit": "iter/sec",
            "range": "stddev: 0.06469604750687087",
            "extra": "mean: 312.184133400001 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.388092064345882,
            "unit": "iter/sec",
            "range": "stddev: 0.0671472309396121",
            "extra": "mean: 418.7443252000037 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 24.15912805905791,
            "unit": "iter/sec",
            "range": "stddev: 0.021169154070576263",
            "extra": "mean: 41.39222233333347 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 11.72673003979161,
            "unit": "iter/sec",
            "range": "stddev: 0.0207108528834044",
            "extra": "mean: 85.2752640000034 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.40299773968025,
            "unit": "iter/sec",
            "range": "stddev: 0.13940473044756135",
            "extra": "mean: 416.1468750000002 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.26516675318313,
            "unit": "iter/sec",
            "range": "stddev: 0.01289205120296215",
            "extra": "mean: 120.98969444444346 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 57.96306273544256,
            "unit": "iter/sec",
            "range": "stddev: 0.005435503744737325",
            "extra": "mean: 17.252366469388303 msec\nrounds: 49"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 25.209864771342932,
            "unit": "iter/sec",
            "range": "stddev: 0.011940325480688465",
            "extra": "mean: 39.667011666668685 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 48.051656684173466,
            "unit": "iter/sec",
            "range": "stddev: 0.004601653851464935",
            "extra": "mean: 20.81093700000077 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 41.707991002078344,
            "unit": "iter/sec",
            "range": "stddev: 0.006833875250336282",
            "extra": "mean: 23.97622076666721 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 220.5182362503182,
            "unit": "iter/sec",
            "range": "stddev: 0.0010872766996775957",
            "extra": "mean: 4.534772348101242 msec\nrounds: 158"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 123.21850991633269,
            "unit": "iter/sec",
            "range": "stddev: 0.0011405814872898622",
            "extra": "mean: 8.115663796608283 msec\nrounds: 59"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 429.7147730290436,
            "unit": "iter/sec",
            "range": "stddev: 0.0004308391730328387",
            "extra": "mean: 2.327125020513111 msec\nrounds: 195"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 338.27684464192197,
            "unit": "iter/sec",
            "range": "stddev: 0.0013961361515673427",
            "extra": "mean: 2.956158589744845 msec\nrounds: 78"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6770.406748594099,
            "unit": "iter/sec",
            "range": "stddev: 0.00006732222166138305",
            "extra": "mean: 147.70161337908593 usec\nrounds: 882"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.96023036795342,
            "unit": "iter/sec",
            "range": "stddev: 0.004631304346756013",
            "extra": "mean: 71.6320557499941 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.659132833344616,
            "unit": "iter/sec",
            "range": "stddev: 0.04575184050659782",
            "extra": "mean: 214.6322150000041 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.901466767701689,
            "unit": "iter/sec",
            "range": "stddev: 0.02809609719891673",
            "extra": "mean: 344.6532667999918 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.605565302959883,
            "unit": "iter/sec",
            "range": "stddev: 0.006726937138669974",
            "extra": "mean: 68.46705206250014 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 182.6748806346392,
            "unit": "iter/sec",
            "range": "stddev: 0.0013390599758656033",
            "extra": "mean: 5.474206396226202 msec\nrounds: 106"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 186.2820077329919,
            "unit": "iter/sec",
            "range": "stddev: 0.001430239753780364",
            "extra": "mean: 5.368204971428879 msec\nrounds: 210"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 158.21164400935132,
            "unit": "iter/sec",
            "range": "stddev: 0.0026621645928920482",
            "extra": "mean: 6.320647296610441 msec\nrounds: 118"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 57.18031831456492,
            "unit": "iter/sec",
            "range": "stddev: 0.002649806578784389",
            "extra": "mean: 17.488535032259186 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 59.25610328129172,
            "unit": "iter/sec",
            "range": "stddev: 0.002467282616132278",
            "extra": "mean: 16.87589876190389 msec\nrounds: 42"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 917.7480542959889,
            "unit": "iter/sec",
            "range": "stddev: 0.0002644884220915431",
            "extra": "mean: 1.089623666668634 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 12.88459059607427,
            "unit": "iter/sec",
            "range": "stddev: 0.013146862927299857",
            "extra": "mean: 77.6120896153801 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.202100489871423,
            "unit": "iter/sec",
            "range": "stddev: 0.023871053084701593",
            "extra": "mean: 161.23569774999424 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 61.75105222277038,
            "unit": "iter/sec",
            "range": "stddev: 0.0035684968819018783",
            "extra": "mean: 16.194056036364266 msec\nrounds: 55"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7778810711013069,
            "unit": "iter/sec",
            "range": "stddev: 0.16594640059588786",
            "extra": "mean: 1.2855435581999983 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 32.67680556961902,
            "unit": "iter/sec",
            "range": "stddev: 0.007396097994649198",
            "extra": "mean: 30.60274658333621 msec\nrounds: 24"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 119.16262701910014,
            "unit": "iter/sec",
            "range": "stddev: 0.00592170015410836",
            "extra": "mean: 8.391892869563154 msec\nrounds: 138"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 213.91843941294297,
            "unit": "iter/sec",
            "range": "stddev: 0.003737817562963766",
            "extra": "mean: 4.674678829671267 msec\nrounds: 182"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797990637960,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7885.943449242814,
            "unit": "iter/sec",
            "range": "stddev: 0.0000328978275926694",
            "extra": "mean: 126.8079090899412 usec\nrounds: 77"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 49.30678797873272,
            "unit": "iter/sec",
            "range": "stddev: 0.0039302994457870374",
            "extra": "mean: 20.281183199995212 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 35.42453530183174,
            "unit": "iter/sec",
            "range": "stddev: 0.0066756329026378645",
            "extra": "mean: 28.229022384615213 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.2305581503739447,
            "unit": "iter/sec",
            "range": "stddev: 0.007874519503800437",
            "extra": "mean: 309.5440334000017 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.304535364475307,
            "unit": "iter/sec",
            "range": "stddev: 0.007643847389882403",
            "extra": "mean: 188.5179249999993 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 102.09067184478177,
            "unit": "iter/sec",
            "range": "stddev: 0.003828661576680529",
            "extra": "mean: 9.795214214285863 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.7998734472880837,
            "unit": "iter/sec",
            "range": "stddev: 0.08622742147028169",
            "extra": "mean: 357.1589998000036 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.6173584742843463,
            "unit": "iter/sec",
            "range": "stddev: 0.08646855710555061",
            "extra": "mean: 276.44481660000224 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.7443326852952126,
            "unit": "iter/sec",
            "range": "stddev: 0.05521196386786289",
            "extra": "mean: 364.3873081999999 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 18.92666360736272,
            "unit": "iter/sec",
            "range": "stddev: 0.01813437762057246",
            "extra": "mean: 52.83551399999453 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.598984416964564,
            "unit": "iter/sec",
            "range": "stddev: 0.005647986140800358",
            "extra": "mean: 73.53490299999994 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.5892651848034576,
            "unit": "iter/sec",
            "range": "stddev: 0.1790597078812523",
            "extra": "mean: 386.20995866667346 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.925113135586061,
            "unit": "iter/sec",
            "range": "stddev: 0.02429341991514902",
            "extra": "mean: 112.0433976363635 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 66.41531404928834,
            "unit": "iter/sec",
            "range": "stddev: 0.002933117748137259",
            "extra": "mean: 15.056768372093776 msec\nrounds: 43"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 31.859239863258757,
            "unit": "iter/sec",
            "range": "stddev: 0.005328075906450008",
            "extra": "mean: 31.388068400000865 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 57.28137747109718,
            "unit": "iter/sec",
            "range": "stddev: 0.0034509965278293705",
            "extra": "mean: 17.45768073584781 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 49.50168520577644,
            "unit": "iter/sec",
            "range": "stddev: 0.004293144620343097",
            "extra": "mean: 20.201332456522273 msec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 215.955267598388,
            "unit": "iter/sec",
            "range": "stddev: 0.0012753293434162852",
            "extra": "mean: 4.630588598837515 msec\nrounds: 172"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 120.31154257155457,
            "unit": "iter/sec",
            "range": "stddev: 0.0017555825997701792",
            "extra": "mean: 8.311754455357066 msec\nrounds: 112"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 354.72506859997526,
            "unit": "iter/sec",
            "range": "stddev: 0.0007600607041039003",
            "extra": "mean: 2.819084661669919 msec\nrounds: 467"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 353.190245085085,
            "unit": "iter/sec",
            "range": "stddev: 0.0015194775327888486",
            "extra": "mean: 2.8313352758627177 msec\nrounds: 87"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 5304.485724495553,
            "unit": "iter/sec",
            "range": "stddev: 0.0001601365656501125",
            "extra": "mean: 188.5196891721484 usec\nrounds: 785"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.118257799061157,
            "unit": "iter/sec",
            "range": "stddev: 0.011273215662772614",
            "extra": "mean: 76.22963470588051 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.297414983752215,
            "unit": "iter/sec",
            "range": "stddev: 0.014575241384469249",
            "extra": "mean: 188.77131640000187 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.0842050425602276,
            "unit": "iter/sec",
            "range": "stddev: 0.026720879380176102",
            "extra": "mean: 324.23265840000397 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 16.738624385533793,
            "unit": "iter/sec",
            "range": "stddev: 0.004122044287547168",
            "extra": "mean: 59.74206583333341 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 200.21210636622857,
            "unit": "iter/sec",
            "range": "stddev: 0.0010743118803473728",
            "extra": "mean: 4.99470295852538 msec\nrounds: 217"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 216.8787732240162,
            "unit": "iter/sec",
            "range": "stddev: 0.0010648398699314241",
            "extra": "mean: 4.6108707880189375 msec\nrounds: 217"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 203.22254511833867,
            "unit": "iter/sec",
            "range": "stddev: 0.0009163090764449462",
            "extra": "mean: 4.920713887416818 msec\nrounds: 151"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 56.332919304586284,
            "unit": "iter/sec",
            "range": "stddev: 0.002734179987825751",
            "extra": "mean: 17.751609757575373 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 51.96650684240143,
            "unit": "iter/sec",
            "range": "stddev: 0.0038410550471556586",
            "extra": "mean: 19.243163736841023 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 871.2900180597579,
            "unit": "iter/sec",
            "range": "stddev: 0.00047971075599446825",
            "extra": "mean: 1.1477234666671166 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 13.422689415791838,
            "unit": "iter/sec",
            "range": "stddev: 0.008526276093888972",
            "extra": "mean: 74.50071807692254 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.977237947327417,
            "unit": "iter/sec",
            "range": "stddev: 0.017310618860042166",
            "extra": "mean: 143.32318999999748 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 65.46227627359346,
            "unit": "iter/sec",
            "range": "stddev: 0.002806747287942527",
            "extra": "mean: 15.275973536584544 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7811181151630868,
            "unit": "iter/sec",
            "range": "stddev: 0.1416691016426384",
            "extra": "mean: 1.280216116600002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 35.997778867930606,
            "unit": "iter/sec",
            "range": "stddev: 0.005438008879896821",
            "extra": "mean: 27.779491719998077 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 174.39407329837366,
            "unit": "iter/sec",
            "range": "stddev: 0.0017092471391459945",
            "extra": "mean: 5.734139819585978 msec\nrounds: 194"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 308.10382568950297,
            "unit": "iter/sec",
            "range": "stddev: 0.0011706864354977138",
            "extra": "mean: 3.245659146757131 msec\nrounds: 293"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "77bc6d554d2a9f3a8bd4355663b7b220934b21ec",
          "message": "refactor(cli): align verb and docstring naming across CLI domains (#1886)\n\nFinish the CLI-vs-library naming alignment: repoint handler docstrings\noff deprecated method names, retire the raster create-empty verb, and\nunify the CRS-reprojection verb to reproject everywhere. User-facing\nverb changes ship as warn-and-forward deprecation shims, so old\nspellings keep working for now.\n\n- docstrings: mesh get, raster warped-view and nc add-var now name the\n  canonical API they already call (mesh[name], spatial.to_crs,\n  variables.add) instead of the deprecated get_data / Dataset.warped_view\n  / add_variable\n- raster create-empty is folded into create: create's placement is now\n  optional (identity transform when omitted) and --bands/--dtype default\n  to 1/float32; create-empty remains as a deprecation shim that warns and\n  forwards (its --cols maps to --columns)\n- reproject is now the canonical verb for raster, vector and mesh export;\n  the old warp / crs spellings warn and forward, and a shared\n  warn_renamed_command helper emits the stderr notice\n- per-domain _add_*_reproject_args helpers keep each alias and its\n  canonical parser in lockstep\n- docs: CLI reference and migration guide updated with the renames,\n  deprecation notes and the pyramids.yaml config-key rename\n\nCloses #1879, #1880, #1881, #1882, #1883",
          "timestamp": "2026-12-22T22:56:01Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/77bc6d554d2a9f3a8bd4355663b7b220934b21ec"
        },
        "date": 1797993866203,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 4206.131813679343,
            "unit": "iter/sec",
            "range": "stddev: 0.00012769400985034813",
            "extra": "mean: 237.74813636314528 usec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 38.44186184670163,
            "unit": "iter/sec",
            "range": "stddev: 0.0022819421443996224",
            "extra": "mean: 26.013308199998164 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 43.28339338687349,
            "unit": "iter/sec",
            "range": "stddev: 0.004307987790490983",
            "extra": "mean: 23.103549000002133 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.3849334483766937,
            "unit": "iter/sec",
            "range": "stddev: 0.007719287465806249",
            "extra": "mean: 295.4267831999971 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.693958086791215,
            "unit": "iter/sec",
            "range": "stddev: 0.008116872155130055",
            "extra": "mean: 149.38844657142982 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 139.15366662035902,
            "unit": "iter/sec",
            "range": "stddev: 0.0007088397144054074",
            "extra": "mean: 7.1863000399997645 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.9249451036942893,
            "unit": "iter/sec",
            "range": "stddev: 0.04642742507439139",
            "extra": "mean: 341.8867584000026 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.026586474587805,
            "unit": "iter/sec",
            "range": "stddev: 0.04323443092406238",
            "extra": "mean: 248.34931679999954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.5681554215364097,
            "unit": "iter/sec",
            "range": "stddev: 0.05221308992735939",
            "extra": "mean: 389.3845331999984 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 15.637331990941451,
            "unit": "iter/sec",
            "range": "stddev: 0.03142501263698758",
            "extra": "mean: 63.9495279999996 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 13.958022002561043,
            "unit": "iter/sec",
            "range": "stddev: 0.01453225457057537",
            "extra": "mean: 71.64338899999716 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.0194737183120464,
            "unit": "iter/sec",
            "range": "stddev: 0.07447769486846438",
            "extra": "mean: 331.1835416666658 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.451221670245559,
            "unit": "iter/sec",
            "range": "stddev: 0.019120722888521593",
            "extra": "mean: 118.32608811111021 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 75.32587435690752,
            "unit": "iter/sec",
            "range": "stddev: 0.0014223234585864816",
            "extra": "mean: 13.275650744680643 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 31.591076013845104,
            "unit": "iter/sec",
            "range": "stddev: 0.009959719584377672",
            "extra": "mean: 31.654509000001774 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 63.88969579102556,
            "unit": "iter/sec",
            "range": "stddev: 0.0035911341144747397",
            "extra": "mean: 15.651976232143333 msec\nrounds: 56"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 53.73591868810444,
            "unit": "iter/sec",
            "range": "stddev: 0.004511992955601702",
            "extra": "mean: 18.609526447369934 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 240.84356547837538,
            "unit": "iter/sec",
            "range": "stddev: 0.001113790583902194",
            "extra": "mean: 4.152072728261396 msec\nrounds: 184"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 150.8707320293254,
            "unit": "iter/sec",
            "range": "stddev: 0.0008191236452963284",
            "extra": "mean: 6.628190813083783 msec\nrounds: 107"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 498.04820381305194,
            "unit": "iter/sec",
            "range": "stddev: 0.0005498187763867294",
            "extra": "mean: 2.0078377802469927 msec\nrounds: 405"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 493.994116663356,
            "unit": "iter/sec",
            "range": "stddev: 0.0009040952900642249",
            "extra": "mean: 2.0243156067412715 msec\nrounds: 89"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 7464.962578730283,
            "unit": "iter/sec",
            "range": "stddev: 0.00006821892289752342",
            "extra": "mean: 133.9591443966877 usec\nrounds: 928"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.860681096542992,
            "unit": "iter/sec",
            "range": "stddev: 0.01505330646663559",
            "extra": "mean: 72.14652678571554 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.721131320345331,
            "unit": "iter/sec",
            "range": "stddev: 0.00884970096470572",
            "extra": "mean: 174.7906041666667 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.148791084638892,
            "unit": "iter/sec",
            "range": "stddev: 0.018944018220981323",
            "extra": "mean: 317.58219999999824 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 16.93666600927871,
            "unit": "iter/sec",
            "range": "stddev: 0.00474709939750833",
            "extra": "mean: 59.04349766666902 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 256.45047883431926,
            "unit": "iter/sec",
            "range": "stddev: 0.0011281170464354903",
            "extra": "mean: 3.8993883128838043 msec\nrounds: 163"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 237.1280171905116,
            "unit": "iter/sec",
            "range": "stddev: 0.0007477339501050981",
            "extra": "mean: 4.217131369999976 msec\nrounds: 300"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 197.27853142921657,
            "unit": "iter/sec",
            "range": "stddev: 0.0009393402242495557",
            "extra": "mean: 5.068975284615799 msec\nrounds: 130"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 72.18690517990188,
            "unit": "iter/sec",
            "range": "stddev: 0.000394108946739106",
            "extra": "mean: 13.852927999999892 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 69.42736293170877,
            "unit": "iter/sec",
            "range": "stddev: 0.003728818538287621",
            "extra": "mean: 14.403542893939894 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1345.1662871519811,
            "unit": "iter/sec",
            "range": "stddev: 0.00008201447159616513",
            "extra": "mean: 743.4025142848506 usec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 17.035633553953847,
            "unit": "iter/sec",
            "range": "stddev: 0.002201902247030191",
            "extra": "mean: 58.70048782353077 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.896200561468131,
            "unit": "iter/sec",
            "range": "stddev: 0.00811601172490576",
            "extra": "mean: 112.40753770000111 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 82.18365306127463,
            "unit": "iter/sec",
            "range": "stddev: 0.0012632209732767218",
            "extra": "mean: 12.167869920000006 msec\nrounds: 75"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0331135804599223,
            "unit": "iter/sec",
            "range": "stddev: 0.05288704249486137",
            "extra": "mean: 967.9477832000032 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 47.77626753185355,
            "unit": "iter/sec",
            "range": "stddev: 0.001955807844392674",
            "extra": "mean: 20.930894179485175 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 177.8445485063759,
            "unit": "iter/sec",
            "range": "stddev: 0.003975307374137298",
            "extra": "mean: 5.622888125604531 msec\nrounds: 207"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 328.1161285008119,
            "unit": "iter/sec",
            "range": "stddev: 0.0011169278731228529",
            "extra": "mean: 3.047701448170432 msec\nrounds: 328"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "e3c58dd61c79ec6fcb387c1bbb6b0acffcd08b5a",
          "message": "feat(cli): expose uncovered class operations across the CLI groups (#1908)\n\nWire ~70 existing, already-tested library operations to new `pyramids`\nCLI verbs so the command surface reaches functionality the classes\nalready offer. All additions are thin forwarding wrappers — no library\nbehaviour change.\n\n- nc / mesh / collection: statistical trend ops mann-kendall, harmonic\n  and anomaly, with one consistent verb and flag spelling across the\n  three temporal domains\n- nc / mesh: the xarray-style analytics tail (diff, rank, sortby,\n  cumsum, cumprod, ffill, bfill, argmin, argmax, idxmin, idxmax, plus\n  transpose on nc)\n- collection: a new `analytics` subgroup exposing the DatasetCollection\n  time-series surface (25 verbs)\n- raster: terrain verbs slope, aspect and hillshade, focal-mean,\n  focal-std and sieve to match the mesh CLI\n- raster: a dedicated resample verb\n- raster advanced: cell lookups xy, rowcol and cell-coords, and band\n  metadata band-color, band-units and color-table (read and in-place\n  write)\n- nc import: from-array to build a cube from a NumPy array\n\nEach verb is locked into the verb-inventory guard and documented in\ndocs/reference/cli. Library methods that are not CLI-shaped were left\nalone: curvefit, groupby, reduce_time and interp_like on collection,\nfocal_apply on raster, and FeatureCollection.open_arrow and\nNetCDFBase.to_xarray.\n\nCloses #1899, #1900, #1902, #1903, #1904, #1905, #1906, #1907",
          "timestamp": "2026-12-23T16:13:05Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/e3c58dd61c79ec6fcb387c1bbb6b0acffcd08b5a"
        },
        "date": 1798044867258,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5503.952181644368,
            "unit": "iter/sec",
            "range": "stddev: 0.00011483375698180645",
            "extra": "mean: 181.68762500062977 usec\nrounds: 24"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 29.41095019556622,
            "unit": "iter/sec",
            "range": "stddev: 0.0037361046124965566",
            "extra": "mean: 34.00094160000151 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 31.54667738265142,
            "unit": "iter/sec",
            "range": "stddev: 0.005646332142423312",
            "extra": "mean: 31.699059392858075 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.747893983412117,
            "unit": "iter/sec",
            "range": "stddev: 0.028099748635876397",
            "extra": "mean: 363.9150585999971 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.016414329722257,
            "unit": "iter/sec",
            "range": "stddev: 0.015920861660951205",
            "extra": "mean: 199.34557519999885 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 64.51647622149156,
            "unit": "iter/sec",
            "range": "stddev: 0.011560108039540036",
            "extra": "mean: 15.499916588235529 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.0339500507045614,
            "unit": "iter/sec",
            "range": "stddev: 0.0797757278688224",
            "extra": "mean: 491.6541582000008 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.9524135876858764,
            "unit": "iter/sec",
            "range": "stddev: 0.08406698446785828",
            "extra": "mean: 338.70593340000426 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.1006342824463267,
            "unit": "iter/sec",
            "range": "stddev: 0.025355261060354115",
            "extra": "mean: 476.04669140000624 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 22.124764111291125,
            "unit": "iter/sec",
            "range": "stddev: 0.0217985697933878",
            "extra": "mean: 45.198222000010446 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 12.98297342756765,
            "unit": "iter/sec",
            "range": "stddev: 0.016519757262086796",
            "extra": "mean: 77.02395799999333 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.6555694361972604,
            "unit": "iter/sec",
            "range": "stddev: 0.16547276293353907",
            "extra": "mean: 376.5670693333429 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 7.225401445020315,
            "unit": "iter/sec",
            "range": "stddev: 0.02242773748244702",
            "extra": "mean: 138.40061450000007 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 56.19209334539688,
            "unit": "iter/sec",
            "range": "stddev: 0.0033637812107285684",
            "extra": "mean: 17.796098000003013 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 12.766938721867024,
            "unit": "iter/sec",
            "range": "stddev: 0.04328289016406756",
            "extra": "mean: 78.32731258333799 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 32.907736047339576,
            "unit": "iter/sec",
            "range": "stddev: 0.008397756171359802",
            "extra": "mean: 30.387991399999237 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 28.040825797300542,
            "unit": "iter/sec",
            "range": "stddev: 0.02313119575950922",
            "extra": "mean: 35.662287809521956 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 178.46231121204818,
            "unit": "iter/sec",
            "range": "stddev: 0.0018820668663389944",
            "extra": "mean: 5.6034240126578005 msec\nrounds: 79"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 100.53422726642259,
            "unit": "iter/sec",
            "range": "stddev: 0.0032095416878301832",
            "extra": "mean: 9.946861155553835 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 256.1760859753099,
            "unit": "iter/sec",
            "range": "stddev: 0.0017939374583364203",
            "extra": "mean: 3.903564988093305 msec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 224.21664230510981,
            "unit": "iter/sec",
            "range": "stddev: 0.005072381359034946",
            "extra": "mean: 4.459972238096486 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 3825.8089309122315,
            "unit": "iter/sec",
            "range": "stddev: 0.0006813713953386573",
            "extra": "mean: 261.38262993744394 usec\nrounds: 481"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 9.072758756585332,
            "unit": "iter/sec",
            "range": "stddev: 0.023110993391326072",
            "extra": "mean: 110.22005840000588 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 3.909455833193854,
            "unit": "iter/sec",
            "range": "stddev: 0.020950405437296364",
            "extra": "mean: 255.79007480001226 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.053490484046859,
            "unit": "iter/sec",
            "range": "stddev: 0.08849111430486761",
            "extra": "mean: 486.97571659999994 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 14.553343945893424,
            "unit": "iter/sec",
            "range": "stddev: 0.0059715332761723075",
            "extra": "mean: 68.71273047059223 msec\nrounds: 17"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 194.85792253662268,
            "unit": "iter/sec",
            "range": "stddev: 0.0015975349729782252",
            "extra": "mean: 5.131944274998901 msec\nrounds: 80"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 186.2840462487049,
            "unit": "iter/sec",
            "range": "stddev: 0.0014003411380903517",
            "extra": "mean: 5.368146226891141 msec\nrounds: 238"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 161.47818463045564,
            "unit": "iter/sec",
            "range": "stddev: 0.0018518712624669997",
            "extra": "mean: 6.192786984127357 msec\nrounds: 63"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 56.53349072257355,
            "unit": "iter/sec",
            "range": "stddev: 0.002673733763696749",
            "extra": "mean: 17.688629999999357 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 55.66907257321274,
            "unit": "iter/sec",
            "range": "stddev: 0.00456396591691207",
            "extra": "mean: 17.96329548484678 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 370.06135391114725,
            "unit": "iter/sec",
            "range": "stddev: 0.0013297725919560698",
            "extra": "mean: 2.7022546111099803 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 12.16018945709878,
            "unit": "iter/sec",
            "range": "stddev: 0.008736177963981491",
            "extra": "mean: 82.23556084615342 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.744193034705191,
            "unit": "iter/sec",
            "range": "stddev: 0.016616282338045834",
            "extra": "mean: 148.27570842857898 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 52.70924921263366,
            "unit": "iter/sec",
            "range": "stddev: 0.004966628250318138",
            "extra": "mean: 18.9720023513504 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7239321402528979,
            "unit": "iter/sec",
            "range": "stddev: 0.05106634475878651",
            "extra": "mean: 1.381344941599997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 25.800662637772263,
            "unit": "iter/sec",
            "range": "stddev: 0.014554159333943687",
            "extra": "mean: 38.758694458335206 msec\nrounds: 24"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 147.7746382267833,
            "unit": "iter/sec",
            "range": "stddev: 0.00361987012399005",
            "extra": "mean: 6.767061059999643 msec\nrounds: 150"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 273.27794416418266,
            "unit": "iter/sec",
            "range": "stddev: 0.0025817476551505078",
            "extra": "mean: 3.659278113564884 msec\nrounds: 317"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "293fcf19d521847449aa21b1fcb3f6917b0dea03",
          "message": "feat(vectorize): trace particles through a flow that changes in time (#1912)\n\nAdds `ds.vector.trace_particles(u_bands, v_bands, times, *, seeds,\nduration, step, rng, wrap)`. Where `trace_streamlines` reads one band\npair and holds the field steady, this takes one pair per time step and\ninterpolates in time as well as between cells, so a parcel sees the\nflow as it changes while it moves. It returns the same shape the steady\ntracer does: one `LineString` per path with one timestamp per vertex. A\nnegative `duration` traces backwards from the last step.\n\n- carries a stage time through the shared `_integrate_paths` rather\n  than adding a second RK4 loop, so the two tracers cannot drift apart;\n  threading it leaves the steady path bit-identical (two schemes side\n  by side, max difference 0.000e+00)\n- samples the two bracketing steps at the parcels and blends the\n  readings, which is exact rather than approximate because both\n  operations are linear, and costs O(parcels) per stage instead of\n  O(cells): 12.88 s to 1.81 s on a 400x400 grid\n- accepts each component either as a band index or as an array the\n  caller already read, which is the only way a staggered pair reaches\n  the de-staggering, since a GDAL raster has one size for every band\n  while a WRF `U` of (60, 74) and `V` of (61, 73) do not\n- brings an Arakawa-C pair onto common cells, and refuses an array\n  that is neither the dataset's grid nor a single stagger of it\n- continues a path across the grid's longitude seam when the columns\n  close the globe, measured against the cell size rather than a fixed\n  number of degrees, and returns the crossing unwrapped so the line\n  stays continuous and its length and bounds are the path's\n- treats a gap in either component, at any time step, as a gap\n  throughout, since a parcel may pass that cell at any moment\n- lifts the CRS setup into a shared `_crs_scaling` and points\n  `trace_streamlines` at it, deleting its own copy of the same 28\n  lines; its output is identical to a verbatim transcription of the\n  deleted block across four CRSs, and that method's 53 exact-value\n  tests pass unchanged\n\nVerified against the issue's definition of done: a flow growing evenly\nfrom 0 to 10 m/s over 3600 s carries a parcel 18,000 m, against 0 m by\nthe first step alone and 36,000 m by the last; an unchanging flow\nreproduces `trace_streamlines` exactly, geometry and timestamps, to\n1e-9; and forwards then backwards closes on the start to within a\nmillimetre. The committed WRF fixture traces end to end, and an\nabsolute CF time origin gives the same path as a relative one.\n\nCloses #1909",
          "timestamp": "2026-12-23T18:26:35Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/293fcf19d521847449aa21b1fcb3f6917b0dea03"
        },
        "date": 1798060110535,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7330.210663557707,
            "unit": "iter/sec",
            "range": "stddev: 0.00004835814093106539",
            "extra": "mean: 136.42172727334025 usec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 48.9831106234586,
            "unit": "iter/sec",
            "range": "stddev: 0.00072307981726212",
            "extra": "mean: 20.415199999999345 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 39.13787591380574,
            "unit": "iter/sec",
            "range": "stddev: 0.0038212832805425328",
            "extra": "mean: 25.550696777779237 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.37339549486519,
            "unit": "iter/sec",
            "range": "stddev: 0.0023804456438638647",
            "extra": "mean: 296.4372251999947 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.7083194440406695,
            "unit": "iter/sec",
            "range": "stddev: 0.0033630737816358236",
            "extra": "mean: 175.18290800000216 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 138.5398878487487,
            "unit": "iter/sec",
            "range": "stddev: 0.0022354947429616724",
            "extra": "mean: 7.218137790697166 msec\nrounds: 43"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.3845336169908173,
            "unit": "iter/sec",
            "range": "stddev: 0.049381599685455",
            "extra": "mean: 295.46168340000065 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.9032592800477794,
            "unit": "iter/sec",
            "range": "stddev: 0.06006132092211797",
            "extra": "mean: 256.1961499999967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.2601522642702303,
            "unit": "iter/sec",
            "range": "stddev: 0.08796520958943252",
            "extra": "mean: 442.44806679999726 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 22.049075730306697,
            "unit": "iter/sec",
            "range": "stddev: 0.021529785733591014",
            "extra": "mean: 45.353375000000064 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 14.807886259677986,
            "unit": "iter/sec",
            "range": "stddev: 0.008801983111613126",
            "extra": "mean: 67.53158299999977 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 2.562590379519634,
            "unit": "iter/sec",
            "range": "stddev: 0.08617455358267459",
            "extra": "mean: 390.23013899999626 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.7301605366430115,
            "unit": "iter/sec",
            "range": "stddev: 0.016049567835296583",
            "extra": "mean: 148.58486577777796 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 56.64965012962196,
            "unit": "iter/sec",
            "range": "stddev: 0.004366933692692638",
            "extra": "mean: 17.652359682925958 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 23.485072201660408,
            "unit": "iter/sec",
            "range": "stddev: 0.008181578257841108",
            "extra": "mean: 42.58023954166509 msec\nrounds: 24"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 49.53535349585091,
            "unit": "iter/sec",
            "range": "stddev: 0.005353532936176131",
            "extra": "mean: 20.187601973684515 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 39.56259172195523,
            "unit": "iter/sec",
            "range": "stddev: 0.005657960265550583",
            "extra": "mean: 25.276402694443572 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 155.14817452646244,
            "unit": "iter/sec",
            "range": "stddev: 0.003816774040966684",
            "extra": "mean: 6.445451279411848 msec\nrounds: 136"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 110.88813048183783,
            "unit": "iter/sec",
            "range": "stddev: 0.0016717245976931724",
            "extra": "mean: 9.018097750000287 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 310.07949284875156,
            "unit": "iter/sec",
            "range": "stddev: 0.0017732908226838985",
            "extra": "mean: 3.2249794748205844 msec\nrounds: 278"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 289.98663371477085,
            "unit": "iter/sec",
            "range": "stddev: 0.0018506555101266552",
            "extra": "mean: 3.4484348026316076 msec\nrounds: 76"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4844.99366349916,
            "unit": "iter/sec",
            "range": "stddev: 0.0001703463833401253",
            "extra": "mean: 206.39861875026236 usec\nrounds: 480"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 10.63675828427066,
            "unit": "iter/sec",
            "range": "stddev: 0.014730741973273245",
            "extra": "mean: 94.01360576922876 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.70903334554208,
            "unit": "iter/sec",
            "range": "stddev: 0.016960532930656382",
            "extra": "mean: 212.35780819999377 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.4411175973797574,
            "unit": "iter/sec",
            "range": "stddev: 0.04369114122526059",
            "extra": "mean: 409.64843359999463 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 12.959150487381836,
            "unit": "iter/sec",
            "range": "stddev: 0.004884610805691272",
            "extra": "mean: 77.16555193750452 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 131.37816502702188,
            "unit": "iter/sec",
            "range": "stddev: 0.0025127462489022627",
            "extra": "mean: 7.6116149117649785 msec\nrounds: 136"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 131.04058348342895,
            "unit": "iter/sec",
            "range": "stddev: 0.0027841152322266613",
            "extra": "mean: 7.63122365161368 msec\nrounds: 155"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 120.50384899216117,
            "unit": "iter/sec",
            "range": "stddev: 0.0029682389135004925",
            "extra": "mean: 8.298490117648031 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 46.18069643963447,
            "unit": "iter/sec",
            "range": "stddev: 0.004318763193211067",
            "extra": "mean: 21.65406927778059 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 39.646592437551746,
            "unit": "iter/sec",
            "range": "stddev: 0.005155091046665768",
            "extra": "mean: 25.22284863636447 msec\nrounds: 22"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 561.0963613434507,
            "unit": "iter/sec",
            "range": "stddev: 0.0007272003761649857",
            "extra": "mean: 1.782225066663538 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.982449971167474,
            "unit": "iter/sec",
            "range": "stddev: 0.010781204261929005",
            "extra": "mean: 100.17580883333466 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.1225692075106455,
            "unit": "iter/sec",
            "range": "stddev: 0.02028383308695017",
            "extra": "mean: 195.2145416666724 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 49.4970568440355,
            "unit": "iter/sec",
            "range": "stddev: 0.003442505712091427",
            "extra": "mean: 20.20322143902385 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.5068330921215982,
            "unit": "iter/sec",
            "range": "stddev: 0.28795340377641376",
            "extra": "mean: 1.9730361248000008 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 28.098354351763223,
            "unit": "iter/sec",
            "range": "stddev: 0.007594898582426083",
            "extra": "mean: 35.58927286206881 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 157.6616671078359,
            "unit": "iter/sec",
            "range": "stddev: 0.0013946903445093612",
            "extra": "mean: 6.342695839414343 msec\nrounds: 137"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 227.8723279301735,
            "unit": "iter/sec",
            "range": "stddev: 0.0024906506838248956",
            "extra": "mean: 4.3884222761195835 msec\nrounds: 134"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "3787fe48e228bd85664c1b3b334f063de1c51097",
          "message": "feat(cli): expose the uncovered class operations across the CLI groups (#1920)\n\nWire the remaining CLI-coverage gaps as ~42 thin forwarding verbs over\nexisting, already-tested library methods. No library behaviour change:\nCLI handlers + argparse registration + per-verb smoke tests + reference\ndocs only.\n\n- mesh: `advanced` selection parity with nc (reduce, cumulative, interp,\n  pad, rolling-exp, groupby-bins, assign/rename/drop/set/reset coords,\n  update); analysis stats/weighted/combine/extract-series; read mesh1d\n  and combine-partitions; inspect dim-values.\n- nc: whole-container reproject/resample, import bytes, calc curvefit\n  (named-model registry), advanced update/broadcast-like, inspect\n  curvilinear-coords.\n- raster: normalize, data-extent, fill-domain, extract-series,\n  change-no-data, streamlines, particles, set-metadata.\n- vector: tess geodesic-azimuth/geodesic-segmentize, inspect schema, plot.\n- collection: plot and animate.\n- Operations that are not CLI-shaped stay library-only (to_xarray /\n  from_xarray, open_arrow, collection curvefit/groupby/interp_like, nc\n  combine/chunk/broadcast-equals, raster fill_gaps/get-tile, mesh\n  voronoi); Mesh2d.aspect_ratios is deferred to a follow-up.\n\nCloses #1914, #1915, #1916, #1917, #1918, #1919\nRefs #1924",
          "timestamp": "2026-12-23T21:13:51Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/3787fe48e228bd85664c1b3b334f063de1c51097"
        },
        "date": 1798067829706,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 6628.960936066872,
            "unit": "iter/sec",
            "range": "stddev: 0.00008390024654587853",
            "extra": "mean: 150.85320454359547 usec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 32.771887325992154,
            "unit": "iter/sec",
            "range": "stddev: 0.004621107768159214",
            "extra": "mean: 30.513958199986746 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 26.574156483850423,
            "unit": "iter/sec",
            "range": "stddev: 0.007550708169201117",
            "extra": "mean: 37.63054532352579 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 2.2549276517940595,
            "unit": "iter/sec",
            "range": "stddev: 0.10823879489955147",
            "extra": "mean: 443.4732081999982 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 2.964902522250453,
            "unit": "iter/sec",
            "range": "stddev: 0.039639162960645805",
            "extra": "mean: 337.27921660000106 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 74.10821582058976,
            "unit": "iter/sec",
            "range": "stddev: 0.006619465969889031",
            "extra": "mean: 13.49378053333415 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.5620183779922312,
            "unit": "iter/sec",
            "range": "stddev: 0.19996423257200238",
            "extra": "mean: 640.1973331999898 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.267722691182403,
            "unit": "iter/sec",
            "range": "stddev: 0.17223631122584893",
            "extra": "mean: 440.9710251999968 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.45035813874815,
            "unit": "iter/sec",
            "range": "stddev: 0.15550814032570046",
            "extra": "mean: 689.4848749999994 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 14.354172890594455,
            "unit": "iter/sec",
            "range": "stddev: 0.04966066209587713",
            "extra": "mean: 69.66615266667493 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 5.854703335527435,
            "unit": "iter/sec",
            "range": "stddev: 0.1225598438155118",
            "extra": "mean: 170.80284733332482 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 1.311883288257792,
            "unit": "iter/sec",
            "range": "stddev: 0.7064911373939745",
            "extra": "mean: 762.2629306666605 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 6.8359185202381205,
            "unit": "iter/sec",
            "range": "stddev: 0.022374506400897935",
            "extra": "mean: 146.28612044445 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 44.59993609992132,
            "unit": "iter/sec",
            "range": "stddev: 0.0049976114953588",
            "extra": "mean: 22.4215567878754 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 17.314424581694634,
            "unit": "iter/sec",
            "range": "stddev: 0.027770380798667314",
            "extra": "mean: 57.75531235714482 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 44.29914892850998,
            "unit": "iter/sec",
            "range": "stddev: 0.007108688643342569",
            "extra": "mean: 22.57379710869392 msec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 40.672192904911746,
            "unit": "iter/sec",
            "range": "stddev: 0.006530410477341257",
            "extra": "mean: 24.586822803922033 msec\nrounds: 51"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 156.80812610339387,
            "unit": "iter/sec",
            "range": "stddev: 0.003614650308266803",
            "extra": "mean: 6.377220523256777 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 94.25213786899573,
            "unit": "iter/sec",
            "range": "stddev: 0.0030791698234899833",
            "extra": "mean: 10.609838913043376 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 269.02128877924133,
            "unit": "iter/sec",
            "range": "stddev: 0.0016507744600274472",
            "extra": "mean: 3.7171779398492113 msec\nrounds: 266"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 169.78224154146395,
            "unit": "iter/sec",
            "range": "stddev: 0.0026458730417660355",
            "extra": "mean: 5.889897500003153 msec\nrounds: 26"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4225.942796896146,
            "unit": "iter/sec",
            "range": "stddev: 0.00023730973815452362",
            "extra": "mean: 236.6335864116467 usec\nrounds: 677"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 10.367617124463225,
            "unit": "iter/sec",
            "range": "stddev: 0.008900772976683008",
            "extra": "mean: 96.45417920000341 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.047162802283809,
            "unit": "iter/sec",
            "range": "stddev: 0.010072854975134915",
            "extra": "mean: 247.08667500000274 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.516724316372964,
            "unit": "iter/sec",
            "range": "stddev: 0.01224858886063447",
            "extra": "mean: 397.34189139999785 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 11.907273813024387,
            "unit": "iter/sec",
            "range": "stddev: 0.017003291681122426",
            "extra": "mean: 83.98227971428541 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 158.14198624909594,
            "unit": "iter/sec",
            "range": "stddev: 0.0017696111374340766",
            "extra": "mean: 6.323431390477535 msec\nrounds: 105"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 164.473596047003,
            "unit": "iter/sec",
            "range": "stddev: 0.001652898667020105",
            "extra": "mean: 6.080003259089814 msec\nrounds: 220"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 146.038579077764,
            "unit": "iter/sec",
            "range": "stddev: 0.001358278604292823",
            "extra": "mean: 6.847505681820627 msec\nrounds: 44"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 54.64493714383152,
            "unit": "iter/sec",
            "range": "stddev: 0.003955885863873878",
            "extra": "mean: 18.299957000003303 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 39.92366921820173,
            "unit": "iter/sec",
            "range": "stddev: 0.007126280491407229",
            "extra": "mean: 25.04779794999621 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1011.5683681102627,
            "unit": "iter/sec",
            "range": "stddev: 0.00041989814834673706",
            "extra": "mean: 988.5639285737316 usec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 11.36413101326592,
            "unit": "iter/sec",
            "range": "stddev: 0.015079930889800749",
            "extra": "mean: 87.99616960000284 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.532213165032642,
            "unit": "iter/sec",
            "range": "stddev: 0.013270343730418405",
            "extra": "mean: 153.0874720000052 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 63.08637941572407,
            "unit": "iter/sec",
            "range": "stddev: 0.003078966191241108",
            "extra": "mean: 15.851282150941657 msec\nrounds: 53"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6019363540571135,
            "unit": "iter/sec",
            "range": "stddev: 0.11334917935223551",
            "extra": "mean: 1.6613052081999968 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 27.90932738117949,
            "unit": "iter/sec",
            "range": "stddev: 0.017237213366095506",
            "extra": "mean: 35.83031530435036 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 152.69951546351868,
            "unit": "iter/sec",
            "range": "stddev: 0.002218366673185425",
            "extra": "mean: 6.548809254335252 msec\nrounds: 173"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 237.50181663986714,
            "unit": "iter/sec",
            "range": "stddev: 0.0024058718801225547",
            "extra": "mean: 4.210494109678063 msec\nrounds: 155"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798171941282,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 6218.632641976176,
            "unit": "iter/sec",
            "range": "stddev: 0.00007684819310329764",
            "extra": "mean: 160.80705479367518 usec\nrounds: 73"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 39.05248242806789,
            "unit": "iter/sec",
            "range": "stddev: 0.005689122744461094",
            "extra": "mean: 25.606566799996244 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 38.10602072002705,
            "unit": "iter/sec",
            "range": "stddev: 0.006889091296488454",
            "extra": "mean: 26.242572199999852 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.422073301683421,
            "unit": "iter/sec",
            "range": "stddev: 0.006145214186507018",
            "extra": "mean: 292.2205084000012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.888427795441268,
            "unit": "iter/sec",
            "range": "stddev: 0.006461625723312078",
            "extra": "mean: 169.8246178333349 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 142.2121996481627,
            "unit": "iter/sec",
            "range": "stddev: 0.000837689588997627",
            "extra": "mean: 7.031745535713745 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.7260079814961826,
            "unit": "iter/sec",
            "range": "stddev: 0.06384099614276431",
            "extra": "mean: 366.8367836000044 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 3.7990924654976466,
            "unit": "iter/sec",
            "range": "stddev: 0.06022111300271328",
            "extra": "mean: 263.2207583999957 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.711164959305569,
            "unit": "iter/sec",
            "range": "stddev: 0.0175124634193626",
            "extra": "mean: 368.84513299999924 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 26.990340831773135,
            "unit": "iter/sec",
            "range": "stddev: 0.02244033060061485",
            "extra": "mean: 37.05029166666899 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 16.73080532426515,
            "unit": "iter/sec",
            "range": "stddev: 0.01556610762753634",
            "extra": "mean: 59.7699859999968 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.3884342974219717,
            "unit": "iter/sec",
            "range": "stddev: 0.07611791369667506",
            "extra": "mean: 295.1215553333384 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.519314712373324,
            "unit": "iter/sec",
            "range": "stddev: 0.015518330073892419",
            "extra": "mean: 117.38033324999897 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 67.45822168982296,
            "unit": "iter/sec",
            "range": "stddev: 0.003695747229762485",
            "extra": "mean: 14.823989944443857 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 28.818416164931914,
            "unit": "iter/sec",
            "range": "stddev: 0.005782582691507666",
            "extra": "mean: 34.70003327999905 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 61.64215847122356,
            "unit": "iter/sec",
            "range": "stddev: 0.004116002157012401",
            "extra": "mean: 16.22266359259354 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 49.38450486589344,
            "unit": "iter/sec",
            "range": "stddev: 0.006589128232780683",
            "extra": "mean: 20.249266499999532 msec\nrounds: 68"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 203.4619962944851,
            "unit": "iter/sec",
            "range": "stddev: 0.0019661199549422903",
            "extra": "mean: 4.914922777778256 msec\nrounds: 135"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 142.4200935941785,
            "unit": "iter/sec",
            "range": "stddev: 0.0011920143628542834",
            "extra": "mean: 7.021481132075843 msec\nrounds: 106"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 336.15410007292695,
            "unit": "iter/sec",
            "range": "stddev: 0.001372225466245898",
            "extra": "mean: 2.9748261282044606 msec\nrounds: 429"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 428.161947361841,
            "unit": "iter/sec",
            "range": "stddev: 0.0009604409305755034",
            "extra": "mean: 2.335564863158885 msec\nrounds: 95"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 5729.896799388622,
            "unit": "iter/sec",
            "range": "stddev: 0.00011991842691512742",
            "extra": "mean: 174.52321307195265 usec\nrounds: 765"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 12.513126269456617,
            "unit": "iter/sec",
            "range": "stddev: 0.008164478998713228",
            "extra": "mean: 79.91608000000028 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.1773568299043795,
            "unit": "iter/sec",
            "range": "stddev: 0.008943579377831495",
            "extra": "mean: 193.14875000000123 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.022077889196312,
            "unit": "iter/sec",
            "range": "stddev: 0.1753620943144114",
            "extra": "mean: 494.54079159999935 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 13.720889343111038,
            "unit": "iter/sec",
            "range": "stddev: 0.009482709372397546",
            "extra": "mean: 72.88157312500144 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 142.34333953210563,
            "unit": "iter/sec",
            "range": "stddev: 0.0017247834034470099",
            "extra": "mean: 7.02526723966912 msec\nrounds: 121"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 175.30373425377744,
            "unit": "iter/sec",
            "range": "stddev: 0.0014804638837647808",
            "extra": "mean: 5.704385044943513 msec\nrounds: 178"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 165.28250764258553,
            "unit": "iter/sec",
            "range": "stddev: 0.0015984099565124075",
            "extra": "mean: 6.050247024097952 msec\nrounds: 83"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 56.23941147459063,
            "unit": "iter/sec",
            "range": "stddev: 0.0031497399187832035",
            "extra": "mean: 17.781124904761977 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 53.158356499548105,
            "unit": "iter/sec",
            "range": "stddev: 0.0036661062115533162",
            "extra": "mean: 18.811717777777815 msec\nrounds: 36"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 655.9012770199315,
            "unit": "iter/sec",
            "range": "stddev: 0.0008500951743969228",
            "extra": "mean: 1.5246196874985074 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 13.256325106153913,
            "unit": "iter/sec",
            "range": "stddev: 0.008941917007697803",
            "extra": "mean: 75.43568764285779 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 7.469463907201005,
            "unit": "iter/sec",
            "range": "stddev: 0.013941138174404975",
            "extra": "mean: 133.87841650000354 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 58.123285583055115,
            "unit": "iter/sec",
            "range": "stddev: 0.0070632504069895255",
            "extra": "mean: 17.204808537037238 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.6733361736897614,
            "unit": "iter/sec",
            "range": "stddev: 0.22579613260436573",
            "extra": "mean: 1.4851422499999956 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 33.71863250536084,
            "unit": "iter/sec",
            "range": "stddev: 0.005892897052125753",
            "extra": "mean: 29.65719323999906 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 143.9741640807358,
            "unit": "iter/sec",
            "range": "stddev: 0.0034337961933400235",
            "extra": "mean: 6.945690613207757 msec\nrounds: 106"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 287.89199484227953,
            "unit": "iter/sec",
            "range": "stddev: 0.0018276942090923684",
            "extra": "mean: 3.47352485624981 msec\nrounds: 320"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798178356517,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 6905.445461640294,
            "unit": "iter/sec",
            "range": "stddev: 0.00004416584373126126",
            "extra": "mean: 144.81325000030682 usec\nrounds: 104"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 34.54995255980712,
            "unit": "iter/sec",
            "range": "stddev: 0.004377079393163083",
            "extra": "mean: 28.943599799998765 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 36.70562058681089,
            "unit": "iter/sec",
            "range": "stddev: 0.0043450188268836015",
            "extra": "mean: 27.24378403124783 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.08246899063635,
            "unit": "iter/sec",
            "range": "stddev: 0.03427591168583485",
            "extra": "mean: 324.41526679999413 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.661002653617755,
            "unit": "iter/sec",
            "range": "stddev: 0.00938489874501276",
            "extra": "mean: 176.647152666663 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 141.0943651028261,
            "unit": "iter/sec",
            "range": "stddev: 0.0014237802849837377",
            "extra": "mean: 7.0874552592601745 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.6489300203722754,
            "unit": "iter/sec",
            "range": "stddev: 0.0765352002317454",
            "extra": "mean: 377.51091660000213 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.182703850346171,
            "unit": "iter/sec",
            "range": "stddev: 0.04205012131174911",
            "extra": "mean: 239.0798000000018 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.0180939257992674,
            "unit": "iter/sec",
            "range": "stddev: 0.03711260266174661",
            "extra": "mean: 331.3349499999987 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 16.63173623223798,
            "unit": "iter/sec",
            "range": "stddev: 0.009301381936875823",
            "extra": "mean: 60.12601366667051 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 2.2396240998188466,
            "unit": "iter/sec",
            "range": "stddev: 0.6745474356035407",
            "extra": "mean: 446.5035003333308 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.2791249958376296,
            "unit": "iter/sec",
            "range": "stddev: 0.12858148671372044",
            "extra": "mean: 304.95940266667293 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 8.400176872780461,
            "unit": "iter/sec",
            "range": "stddev: 0.013030954380185818",
            "extra": "mean: 119.04511239999636 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 78.88418895312614,
            "unit": "iter/sec",
            "range": "stddev: 0.0029521971283322226",
            "extra": "mean: 12.6768115800013 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 33.23253248726177,
            "unit": "iter/sec",
            "range": "stddev: 0.011395480343344509",
            "extra": "mean: 30.090995935482983 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 67.87563788502605,
            "unit": "iter/sec",
            "range": "stddev: 0.003296970707225508",
            "extra": "mean: 14.732826551021018 msec\nrounds: 49"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 54.14170857736407,
            "unit": "iter/sec",
            "range": "stddev: 0.003665015926904341",
            "extra": "mean: 18.470048808509283 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 241.02354625805543,
            "unit": "iter/sec",
            "range": "stddev: 0.001394687136055695",
            "extra": "mean: 4.148972229166918 msec\nrounds: 192"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 142.43774386534932,
            "unit": "iter/sec",
            "range": "stddev: 0.0026086883495440565",
            "extra": "mean: 7.020611060403555 msec\nrounds: 149"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 488.2815309794251,
            "unit": "iter/sec",
            "range": "stddev: 0.0006443778900535387",
            "extra": "mean: 2.0479988214875515 msec\nrounds: 605"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 571.1148018686538,
            "unit": "iter/sec",
            "range": "stddev: 0.0010579593220597194",
            "extra": "mean: 1.7509614472047639 msec\nrounds: 161"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6931.952715556135,
            "unit": "iter/sec",
            "range": "stddev: 0.0000767474693997078",
            "extra": "mean: 144.25949527264947 usec\nrounds: 1375"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.553635143000093,
            "unit": "iter/sec",
            "range": "stddev: 0.010726950310320482",
            "extra": "mean: 73.78094433333331 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.5272684877974925,
            "unit": "iter/sec",
            "range": "stddev: 0.012679180998200208",
            "extra": "mean: 180.92119140000023 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.1285979697909907,
            "unit": "iter/sec",
            "range": "stddev: 0.007447606547570653",
            "extra": "mean: 319.63199159999647 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 16.43657994799777,
            "unit": "iter/sec",
            "range": "stddev: 0.005374128551988107",
            "extra": "mean: 60.83990727777985 msec\nrounds: 18"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 204.1017564614309,
            "unit": "iter/sec",
            "range": "stddev: 0.0010865169267613617",
            "extra": "mean: 4.899516875000387 msec\nrounds: 240"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 207.54232256044324,
            "unit": "iter/sec",
            "range": "stddev: 0.001038263415758991",
            "extra": "mean: 4.818294349138194 msec\nrounds: 232"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 192.58875326395273,
            "unit": "iter/sec",
            "range": "stddev: 0.001198560590069707",
            "extra": "mean: 5.192411202898484 msec\nrounds: 69"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 58.72709054731524,
            "unit": "iter/sec",
            "range": "stddev: 0.003907927402821766",
            "extra": "mean: 17.02791659999434 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 67.32463035790644,
            "unit": "iter/sec",
            "range": "stddev: 0.004246079269643303",
            "extra": "mean: 14.853404982453979 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 1454.4718661237946,
            "unit": "iter/sec",
            "range": "stddev: 0.00006834649181165116",
            "extra": "mean: 687.534783787208 usec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 13.725055830149367,
            "unit": "iter/sec",
            "range": "stddev: 0.012043415979465826",
            "extra": "mean: 72.85944861538077 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.107460789448416,
            "unit": "iter/sec",
            "range": "stddev: 0.01092140915102988",
            "extra": "mean: 123.34318055555273 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 75.58805446136469,
            "unit": "iter/sec",
            "range": "stddev: 0.004184028530458161",
            "extra": "mean: 13.229603634144729 msec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0148707659496945,
            "unit": "iter/sec",
            "range": "stddev: 0.10172942486083822",
            "extra": "mean: 985.3471334000062 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 43.2646683993756,
            "unit": "iter/sec",
            "range": "stddev: 0.004523040309882609",
            "extra": "mean: 23.113548236843346 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 184.51470535815764,
            "unit": "iter/sec",
            "range": "stddev: 0.0016775507885456726",
            "extra": "mean: 5.419622235847928 msec\nrounds: 212"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 318.22528192929025,
            "unit": "iter/sec",
            "range": "stddev: 0.0024762409483432145",
            "extra": "mean: 3.142427886110571 msec\nrounds: 360"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798180652223,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7354.631763240854,
            "unit": "iter/sec",
            "range": "stddev: 0.00004547959030582527",
            "extra": "mean: 135.96873809482818 usec\nrounds: 84"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 43.16781185547112,
            "unit": "iter/sec",
            "range": "stddev: 0.001804201772485036",
            "extra": "mean: 23.165408600002024 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 39.43365729338891,
            "unit": "iter/sec",
            "range": "stddev: 0.0011616788784086529",
            "extra": "mean: 25.35904779412005 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.3644236900414186,
            "unit": "iter/sec",
            "range": "stddev: 0.0030056215745870715",
            "extra": "mean: 297.2277251999998 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.0964671987645165,
            "unit": "iter/sec",
            "range": "stddev: 0.0022551560738061655",
            "extra": "mean: 164.0294234999994 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 139.49376533837503,
            "unit": "iter/sec",
            "range": "stddev: 0.0005443619177672961",
            "extra": "mean: 7.168779174999429 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.0883409928606187,
            "unit": "iter/sec",
            "range": "stddev: 0.08890997530328974",
            "extra": "mean: 323.798441400001 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.156468452655453,
            "unit": "iter/sec",
            "range": "stddev: 0.05098263889132383",
            "extra": "mean: 240.58885840000244 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 3.2672359691168533,
            "unit": "iter/sec",
            "range": "stddev: 0.017632183144729863",
            "extra": "mean: 306.0691083999984 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 31.69376788432952,
            "unit": "iter/sec",
            "range": "stddev: 0.01216173868363673",
            "extra": "mean: 31.551944333334824 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 18.407773602793622,
            "unit": "iter/sec",
            "range": "stddev: 0.008828668313256334",
            "extra": "mean: 54.324874999996574 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.8305152373184908,
            "unit": "iter/sec",
            "range": "stddev: 0.08301372800965406",
            "extra": "mean: 261.06148599999796 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 10.434572679940977,
            "unit": "iter/sec",
            "range": "stddev: 0.005207452398685205",
            "extra": "mean: 95.83526136363605 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 88.24145058090757,
            "unit": "iter/sec",
            "range": "stddev: 0.0010433164266650259",
            "extra": "mean: 11.332542625000386 msec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 41.92988188235572,
            "unit": "iter/sec",
            "range": "stddev: 0.0017780141279829626",
            "extra": "mean: 23.849339781250478 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 59.96897314364106,
            "unit": "iter/sec",
            "range": "stddev: 0.009380193380320883",
            "extra": "mean: 16.675289696969525 msec\nrounds: 66"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 57.38665230035403,
            "unit": "iter/sec",
            "range": "stddev: 0.0030579063835048117",
            "extra": "mean: 17.425654920000113 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 237.4958321353649,
            "unit": "iter/sec",
            "range": "stddev: 0.001872736312077664",
            "extra": "mean: 4.210600207207142 msec\nrounds: 111"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 137.5912171690464,
            "unit": "iter/sec",
            "range": "stddev: 0.0018634111787339063",
            "extra": "mean: 7.267905761538446 msec\nrounds: 130"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 406.04382540762487,
            "unit": "iter/sec",
            "range": "stddev: 0.0010737040419082238",
            "extra": "mean: 2.462788343095985 msec\nrounds: 239"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 463.63548718027204,
            "unit": "iter/sec",
            "range": "stddev: 0.001428325900871049",
            "extra": "mean: 2.156866822429356 msec\nrounds: 107"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 6061.934447469307,
            "unit": "iter/sec",
            "range": "stddev: 0.000478919152370718",
            "extra": "mean: 164.96384259276718 usec\nrounds: 756"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 14.737227367412537,
            "unit": "iter/sec",
            "range": "stddev: 0.0052222837944149066",
            "extra": "mean: 67.85536892857026 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.690172038700358,
            "unit": "iter/sec",
            "range": "stddev: 0.004458291310751163",
            "extra": "mean: 175.7416108333345 msec\nrounds: 6"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.3385851146795,
            "unit": "iter/sec",
            "range": "stddev: 0.006541525440445111",
            "extra": "mean: 299.5280831999992 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 17.49389585492001,
            "unit": "iter/sec",
            "range": "stddev: 0.003948009341174766",
            "extra": "mean: 57.16279599999783 msec\nrounds: 19"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 215.07198296009398,
            "unit": "iter/sec",
            "range": "stddev: 0.0008251829496722354",
            "extra": "mean: 4.649606081818418 msec\nrounds: 220"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 218.02524903701158,
            "unit": "iter/sec",
            "range": "stddev: 0.0008669750270694391",
            "extra": "mean: 4.586624734597789 msec\nrounds: 211"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 199.45798489355468,
            "unit": "iter/sec",
            "range": "stddev: 0.00035164106770605775",
            "extra": "mean: 5.013587199999403 msec\nrounds: 160"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 67.92638006470955,
            "unit": "iter/sec",
            "range": "stddev: 0.001491869858015333",
            "extra": "mean: 14.721820875002578 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 61.97988952276431,
            "unit": "iter/sec",
            "range": "stddev: 0.0032814750913891626",
            "extra": "mean: 16.13426560937503 msec\nrounds: 64"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 990.563430498341,
            "unit": "iter/sec",
            "range": "stddev: 0.0003237394830042562",
            "extra": "mean: 1.0095264666664623 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 16.23915334551411,
            "unit": "iter/sec",
            "range": "stddev: 0.0037234716898062125",
            "extra": "mean: 61.57956506249995 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 8.589115105471626,
            "unit": "iter/sec",
            "range": "stddev: 0.010171290315088144",
            "extra": "mean: 116.42642899999771 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 81.86845807557847,
            "unit": "iter/sec",
            "range": "stddev: 0.0011786539307467262",
            "extra": "mean: 12.214716430555347 msec\nrounds: 72"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 1.0292297210309218,
            "unit": "iter/sec",
            "range": "stddev: 0.08504584235639699",
            "extra": "mean: 971.6003915999977 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 41.16888206713335,
            "unit": "iter/sec",
            "range": "stddev: 0.00300121976916344",
            "extra": "mean: 24.290190789473417 msec\nrounds: 38"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 206.5200447456901,
            "unit": "iter/sec",
            "range": "stddev: 0.0009297849474188255",
            "extra": "mean: 4.842144990000392 msec\nrounds: 200"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 340.5797241077922,
            "unit": "iter/sec",
            "range": "stddev: 0.000714141007956935",
            "extra": "mean: 2.9361700923907725 msec\nrounds: 184"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "165c77acb3fc6369040ed2ac82bac069080cb9eb",
          "message": "fix(ugrid)!: stop eight mesh operations from failing quietly (#1980)\n\nFix eight mesh bugs, several of which gave a wrong answer without an\nerror or a warning.\n\n- crop(bbox=, epsg=) keeps the faces along edges that curve in the\n  mesh CRS\n- crop(bbox=) refuses a malformed box and handles one that crosses the\n  180 line; selection.subset shares the same code\n- crop(mask) and burn reproject features that declare another CRS\n- focal_std is right for values far larger than their spread\n- to_geodataframe(crs=) on a mesh warns when it replaces another CRS\n- to_geodataframe(mask=, touch=True) on a raster and a cube takes every\n  cell the mask overlaps, as documented\n- to_dataset checks its cell size and bounds, and gives a mesh without\n  height one row\n- Mesh1d, Network, Mesh3d and Mesh1d2d give the same advice when no\n  driver reads a file\n- the spatial index builds the face polygons once\n\nBREAKING CHANGE: to_geodataframe(mask=) on a raster or a cube returns\n every cell the mask overlaps; pass touch=False for the old rows. On a\n mesh, crop, subset, burn and focal_std can return different, corrected\n results, and crop, subset and to_dataset raise for boxes, bounds or\n cell sizes that are not valid.\n\nCloses #1944, #1945, #1948, #1959, #1966, #1974, #1975, #1976",
          "timestamp": "2026-12-25T01:54:44Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/165c77acb3fc6369040ed2ac82bac069080cb9eb"
        },
        "date": 1798182024419,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7866.184309706279,
            "unit": "iter/sec",
            "range": "stddev: 0.00002505547372697192",
            "extra": "mean: 127.12643902407363 usec\nrounds: 82"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 48.89489374685001,
            "unit": "iter/sec",
            "range": "stddev: 0.0025254373829726403",
            "extra": "mean: 20.452033399999436 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 47.63298654307116,
            "unit": "iter/sec",
            "range": "stddev: 0.0027686021806458587",
            "extra": "mean: 20.993854733332128 msec\nrounds: 45"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.540402948157565,
            "unit": "iter/sec",
            "range": "stddev: 0.015221809947209886",
            "extra": "mean: 282.45372479999844 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 6.620823247860834,
            "unit": "iter/sec",
            "range": "stddev: 0.001598944419002457",
            "extra": "mean: 151.03861900000075 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 154.40204823326675,
            "unit": "iter/sec",
            "range": "stddev: 0.0004801543642005735",
            "extra": "mean: 6.476598020832114 msec\nrounds: 48"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 3.604746189936134,
            "unit": "iter/sec",
            "range": "stddev: 0.050278893410660566",
            "extra": "mean: 277.4120415999988 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 4.139201765999382,
            "unit": "iter/sec",
            "range": "stddev: 0.041227324902506385",
            "extra": "mean: 241.5924751999995 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.5287167381937645,
            "unit": "iter/sec",
            "range": "stddev: 0.06493130800167574",
            "extra": "mean: 395.45750019999844 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 24.70443063340147,
            "unit": "iter/sec",
            "range": "stddev: 0.01687441698780803",
            "extra": "mean: 40.47856900000587 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 17.307908723120526,
            "unit": "iter/sec",
            "range": "stddev: 0.005815337406791386",
            "extra": "mean: 57.77705533333233 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.0030295553153783,
            "unit": "iter/sec",
            "range": "stddev: 0.05555090436585642",
            "extra": "mean: 332.9970556666666 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 7.969736840626889,
            "unit": "iter/sec",
            "range": "stddev: 0.010313845647948433",
            "extra": "mean: 125.47465744444095 msec\nrounds: 9"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 59.716990530982756,
            "unit": "iter/sec",
            "range": "stddev: 0.00525531476708821",
            "extra": "mean: 16.745652972602056 msec\nrounds: 73"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 29.517970247074167,
            "unit": "iter/sec",
            "range": "stddev: 0.005982568886985566",
            "extra": "mean: 33.877668133333806 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 52.92566855346298,
            "unit": "iter/sec",
            "range": "stddev: 0.003901051925957693",
            "extra": "mean: 18.894423581817357 msec\nrounds: 55"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 43.92604274614886,
            "unit": "iter/sec",
            "range": "stddev: 0.006591294331120976",
            "extra": "mean: 22.765538106381623 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 212.21956231195787,
            "unit": "iter/sec",
            "range": "stddev: 0.0013535499854177182",
            "extra": "mean: 4.7121009444455595 msec\nrounds: 54"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 126.39230531918983,
            "unit": "iter/sec",
            "range": "stddev: 0.002008412609014186",
            "extra": "mean: 7.911874045454035 msec\nrounds: 88"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 322.1684067819906,
            "unit": "iter/sec",
            "range": "stddev: 0.000896897043985509",
            "extra": "mean: 3.1039666800000467 msec\nrounds: 275"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 257.8306142969064,
            "unit": "iter/sec",
            "range": "stddev: 0.0018199896452920606",
            "extra": "mean: 3.8785153684210827 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4809.024401981736,
            "unit": "iter/sec",
            "range": "stddev: 0.00014274878682157856",
            "extra": "mean: 207.9423842365851 usec\nrounds: 609"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 9.644510689909266,
            "unit": "iter/sec",
            "range": "stddev: 0.017305553097250306",
            "extra": "mean: 103.68592375000081 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 3.924264187593229,
            "unit": "iter/sec",
            "range": "stddev: 0.029053713715797905",
            "extra": "mean: 254.8248416000007 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.6690307759789267,
            "unit": "iter/sec",
            "range": "stddev: 0.00935206531415117",
            "extra": "mean: 374.6678416000009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 13.699283824274126,
            "unit": "iter/sec",
            "range": "stddev: 0.006044107479263315",
            "extra": "mean: 72.99651666666497 msec\nrounds: 15"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 183.8724055998701,
            "unit": "iter/sec",
            "range": "stddev: 0.001103516051218833",
            "extra": "mean: 5.438553962121581 msec\nrounds: 132"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 190.70347786485357,
            "unit": "iter/sec",
            "range": "stddev: 0.001313464542609026",
            "extra": "mean: 5.243742857739979 msec\nrounds: 239"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 156.7303039077418,
            "unit": "iter/sec",
            "range": "stddev: 0.0014182640137177047",
            "extra": "mean: 6.380387041096041 msec\nrounds: 73"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 57.849986765996704,
            "unit": "iter/sec",
            "range": "stddev: 0.002896637654685843",
            "extra": "mean: 17.286088656251586 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 59.17275255593493,
            "unit": "iter/sec",
            "range": "stddev: 0.0034909138019167006",
            "extra": "mean: 16.89967014893752 msec\nrounds: 47"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 749.7677935063459,
            "unit": "iter/sec",
            "range": "stddev: 0.0006282129038577926",
            "extra": "mean: 1.333746272727219 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 12.973642180485921,
            "unit": "iter/sec",
            "range": "stddev: 0.011479031870068396",
            "extra": "mean: 77.07935721428579 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 6.452452168029805,
            "unit": "iter/sec",
            "range": "stddev: 0.008724369417738364",
            "extra": "mean: 154.9798392857115 msec\nrounds: 7"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 56.51612822291504,
            "unit": "iter/sec",
            "range": "stddev: 0.0035229713056717147",
            "extra": "mean: 17.694064180329672 msec\nrounds: 61"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.7754524078602052,
            "unit": "iter/sec",
            "range": "stddev: 0.16074917131485436",
            "extra": "mean: 1.289569791599996 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 34.715749181486636,
            "unit": "iter/sec",
            "range": "stddev: 0.004174046656441419",
            "extra": "mean: 28.805370000002313 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 171.29825532912702,
            "unit": "iter/sec",
            "range": "stddev: 0.0017043968949148971",
            "extra": "mean: 5.837771074075634 msec\nrounds: 162"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 341.2713883495812,
            "unit": "iter/sec",
            "range": "stddev: 0.0006325675092967272",
            "extra": "mean: 2.930219274566465 msec\nrounds: 346"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1c772df5a4f0d5ab349251fb02acc2bc49a110f1",
          "message": "fix(io,errors)!: unify archive detection and complete the error facade (#1988)\n\nFour audit findings with two roots: the archive-detection vocabulary and\nthe public error facade. Each was verified against the code before any\nfix was written; #1960 reproduced with a different mechanism than its\ntitle stated.\n\n- Derive every archive matcher from the single vocabulary in\n  `base.remote`, so a newly supported extension is declared in one\n  place. The lookahead anchors a match to the end of a path segment\n  while still allowing the documented mid-path member form\n  (`bundle.zip/internal.asc`), and matching the longest extension first\n  makes the `zip -> tar -> gzip` precedence explicit rather than a\n  consequence of statement order. `.tgz` and every uppercase spelling\n  now resolve, and a directory merely named `data.zip.d` no longer\n  becomes an archive.\n- Classify archives for `load_resource` by that same vocabulary instead\n  of `sniff_format`, which knew only `.zip`, and route zip, tar and gzip\n  containers through one `_load_archive`. `_resource._is_archive` asks\n  the shared classifier rather than keeping a second suffix table -- the\n  drift that made `.tgz` an archive on one side and an unknown kind on\n  the other, which silently degraded a member listing to `[]`.\n- Validate tar members against the destination before extracting, and\n  refuse an escaping member by name, with `filter=\"data\"` as a second\n  guard (tarslip, CWE-22).\n- Re-export the ten `*Error` / `*Warning` classes that were unreachable\n  from `pyramids.errors` -- three more than reported -- which broke the\n  module's own documented `filterwarnings` recipe with AttributeError.\n  Five move back to `base/_errors.py`, and `NoMeshTopologyError` gains\n  `_PyramidsError` while staying a `ValueError`. A reachability guard\n  walks every such class and fails if one is unreachable.\n- Name `.tgz` in all nine places that list the recognised extensions,\n  including the refusal users read.\n\nBREAKING CHANGE: `load_resource` on an archive holding several readable\nmembers now reads the first and warns which ones it skipped, instead of\nextracting and returning the extraction directory `Path`. An archive\nwith no readable member still returns the directory. The member chosen\nis the first in sorted order, mirroring the multi-layer vector policy\nwhere `layer=None` reads the first and warns that others exist.\n\nCloses #1950, #1951, #1952, #1960",
          "timestamp": "2026-12-25T19:04:18Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/1c772df5a4f0d5ab349251fb02acc2bc49a110f1"
        },
        "date": 1798234165924,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 5762.015917507986,
            "unit": "iter/sec",
            "range": "stddev: 0.00007549798547893176",
            "extra": "mean: 173.5503709667796 usec\nrounds: 62"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 31.932345731024196,
            "unit": "iter/sec",
            "range": "stddev: 0.005125460426224747",
            "extra": "mean: 31.316208599997708 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 33.01937875144929,
            "unit": "iter/sec",
            "range": "stddev: 0.005742705290096909",
            "extra": "mean: 30.28524575000091 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0703198430104823,
            "unit": "iter/sec",
            "range": "stddev: 0.012423296767945914",
            "extra": "mean: 325.6989666000038 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 5.268601885606303,
            "unit": "iter/sec",
            "range": "stddev: 0.026290247004890976",
            "extra": "mean: 189.80367499999886 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 121.24450494940213,
            "unit": "iter/sec",
            "range": "stddev: 0.00088347997491777",
            "extra": "mean: 8.247796470589087 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 2.1682452823624847,
            "unit": "iter/sec",
            "range": "stddev: 0.08123822444673517",
            "extra": "mean: 461.2024332000004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.671475082450919,
            "unit": "iter/sec",
            "range": "stddev: 0.16266608734379234",
            "extra": "mean: 374.32503359999885 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 2.3146602801646616,
            "unit": "iter/sec",
            "range": "stddev: 0.07914737141308958",
            "extra": "mean: 432.028841799999 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 23.603732606151315,
            "unit": "iter/sec",
            "range": "stddev: 0.03213608377118594",
            "extra": "mean: 42.366180666671006 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 7.937497498861949,
            "unit": "iter/sec",
            "range": "stddev: 0.08378861310206681",
            "extra": "mean: 125.984291666659 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 3.179627635651782,
            "unit": "iter/sec",
            "range": "stddev: 0.07884729442576288",
            "extra": "mean: 314.5022356666658 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 9.357733063099923,
            "unit": "iter/sec",
            "range": "stddev: 0.008391002440710041",
            "extra": "mean: 106.86348854545454 msec\nrounds: 11"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 68.72429314313015,
            "unit": "iter/sec",
            "range": "stddev: 0.0041809398112427456",
            "extra": "mean: 14.550895385963857 msec\nrounds: 57"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 27.613086846421847,
            "unit": "iter/sec",
            "range": "stddev: 0.005998383697209336",
            "extra": "mean: 36.21471244999839 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 58.94995701753701,
            "unit": "iter/sec",
            "range": "stddev: 0.0038447505564918817",
            "extra": "mean: 16.963540782608376 msec\nrounds: 46"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 43.78048494452871,
            "unit": "iter/sec",
            "range": "stddev: 0.007972337932057951",
            "extra": "mean: 22.841227119047044 msec\nrounds: 42"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 211.13699509912485,
            "unit": "iter/sec",
            "range": "stddev: 0.001833692332398098",
            "extra": "mean: 4.736261400000122 msec\nrounds: 150"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 134.96042253853827,
            "unit": "iter/sec",
            "range": "stddev: 0.0011412602071425328",
            "extra": "mean: 7.4095796470587345 msec\nrounds: 102"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 407.6527505590308,
            "unit": "iter/sec",
            "range": "stddev: 0.001071489244906207",
            "extra": "mean: 2.4530682023576666 msec\nrounds: 509"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 470.86967926516854,
            "unit": "iter/sec",
            "range": "stddev: 0.0008861008718107275",
            "extra": "mean: 2.12372986419636 msec\nrounds: 81"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 7098.019817664296,
            "unit": "iter/sec",
            "range": "stddev: 0.00005770804524835086",
            "extra": "mean: 140.88436291927178 usec\nrounds: 507"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 13.768247691759711,
            "unit": "iter/sec",
            "range": "stddev: 0.008507644728058688",
            "extra": "mean: 72.6308839285699 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 5.843120402242826,
            "unit": "iter/sec",
            "range": "stddev: 0.014780301504797779",
            "extra": "mean: 171.1414332000004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 3.31343432018007,
            "unit": "iter/sec",
            "range": "stddev: 0.01737750503436428",
            "extra": "mean: 301.8016666000051 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 17.155622729958832,
            "unit": "iter/sec",
            "range": "stddev: 0.005180696851427088",
            "extra": "mean: 58.28992720000201 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 221.01601038924093,
            "unit": "iter/sec",
            "range": "stddev: 0.0006178810233248292",
            "extra": "mean: 4.52455909523865 msec\nrounds: 210"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 224.78632228114526,
            "unit": "iter/sec",
            "range": "stddev: 0.0005371187935083745",
            "extra": "mean: 4.448669251100063 msec\nrounds: 227"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 185.01573689505696,
            "unit": "iter/sec",
            "range": "stddev: 0.0009181500705470558",
            "extra": "mean: 5.404945637501157 msec\nrounds: 160"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 67.54477599213637,
            "unit": "iter/sec",
            "range": "stddev: 0.0011673078021297576",
            "extra": "mean: 14.804993951218687 msec\nrounds: 41"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 67.0827423448405,
            "unit": "iter/sec",
            "range": "stddev: 0.0016010563376302328",
            "extra": "mean: 14.906963625003211 msec\nrounds: 64"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 835.2010734831744,
            "unit": "iter/sec",
            "range": "stddev: 0.0007350422514827269",
            "extra": "mean: 1.1973164687510973 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 15.79019718392293,
            "unit": "iter/sec",
            "range": "stddev: 0.008960867669716687",
            "extra": "mean: 63.33043142856809 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 9.289128184302603,
            "unit": "iter/sec",
            "range": "stddev: 0.0034282234679408738",
            "extra": "mean: 107.65272910001045 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 78.41257945459495,
            "unit": "iter/sec",
            "range": "stddev: 0.003523137976174742",
            "extra": "mean: 12.753055784614931 msec\nrounds: 65"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.9511319879949427,
            "unit": "iter/sec",
            "range": "stddev: 0.11599898931618552",
            "extra": "mean: 1.0513787913999977 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 44.29930751453749,
            "unit": "iter/sec",
            "range": "stddev: 0.0031760595742280945",
            "extra": "mean: 22.57371629729957 msec\nrounds: 37"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 181.85462294120381,
            "unit": "iter/sec",
            "range": "stddev: 0.002862582345613538",
            "extra": "mean: 5.498897876922899 msec\nrounds: 195"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 294.11615797198334,
            "unit": "iter/sec",
            "range": "stddev: 0.0010800887499735046",
            "extra": "mean: 3.400017213931025 msec\nrounds: 201"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Mostafa Farrag",
            "username": "MAfarrag",
            "email": "moah.farag@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "fed10bc3810953e36e32a912b58da91c1c4b4a49",
          "message": "fix(netcdf): keep every variable's dates and write every CF grid mapping (#2050)\n\nWhole-file operations and variable copies could lose a variable's dates\nor give it another variable's:\n\n- keep the time units in `to_crs`, `crop` and `resample`, which dropped\n  them on every file\n- write a variable whose dates differ from the container's on its own\n  time dimension, such as `time_2`, with a warning; `update`,\n  `variables.set` and `variables.add` could silently change its dates\n- keep the separate time axes of a grouped file apart in `cumsum`,\n  `pad`, `weighted` and the other whole-file operations\n- bring the dates along when `variables.add` copies into a container\n  that has no time dimension\n\nOther fixes:\n\n- write `sinusoidal`, `lambert_cylindrical_equal_area` and\n  `vertical_perspective` grids as such, not as `latitude_longitude`\n- accept grids named `yc`/`xc`, `ydim`/`xdim`, `north`/`east` and\n  similar, without attributes, in whole-file operations\n- refuse a bad `rolling_exp` or `coarsen` option on a mesh in the same\n  words as on a NetCDF cube\n\nDeclarations, docs and guards:\n\n- declare the `datetime64[ns]` range and the written CF version once;\n  files still claim `CF-1.8`\n- correct the public API page, state where an operation lives on each\n  class, and hold both with tests\n- document and type `shape` on `DatasetCollection`, and publish the\n  `attach_data` documentation\n\n`LabeledDataset.variables` is unchanged, since it is already deprecated\nin favour of `variable_names`.\n\nCloses #2027, #2028, #2029, #2030, #2031, #2032, #2033, #2035, #2036, #2037, #2038",
          "timestamp": "2026-12-26T00:40:07Z",
          "url": "https://github.com/serapeum-org/pyramids-core/commit/fed10bc3810953e36e32a912b58da91c1c4b4a49"
        },
        "date": 1798253803004,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_from_dataset",
            "value": 7228.209678433789,
            "unit": "iter/sec",
            "range": "stddev: 0.000046140670221232146",
            "extra": "mean: 138.3468444452597 usec\nrounds: 90"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_mean_reduction",
            "value": 42.032274599736695,
            "unit": "iter/sec",
            "range": "stddev: 0.000890643779944764",
            "extra": "mean: 23.791241600002877 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_apply",
            "value": 32.65108030343755,
            "unit": "iter/sec",
            "range": "stddev: 0.0032313149483914603",
            "extra": "mean: 30.626858000000645 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_to_cog_stack",
            "value": 3.0852826093323538,
            "unit": "iter/sec",
            "range": "stddev: 0.020217974854692334",
            "extra": "mean: 324.11941680000496 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_collection.py::test_merge",
            "value": 4.373676106284058,
            "unit": "iter/sec",
            "range": "stddev: 0.018958749851784737",
            "extra": "mean: 228.64061619999916 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_fishnet_build",
            "value": 95.89313730150894,
            "unit": "iter/sec",
            "range": "stddev: 0.0020759410783340693",
            "extra": "mean: 10.428274933333151 msec\nrounds: 30"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_rasterize",
            "value": 1.9392792589278736,
            "unit": "iter/sec",
            "range": "stddev: 0.09587331270220245",
            "extra": "mean: 515.655491800004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_with_centroid",
            "value": 2.8580308914362043,
            "unit": "iter/sec",
            "range": "stddev: 0.07759839905950594",
            "extra": "mean: 349.8912495999946 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_feature.py::test_geodesic_area",
            "value": 1.3771979924680735,
            "unit": "iter/sec",
            "range": "stddev: 0.09710665501888135",
            "extra": "mean: 726.1120081999991 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_interpreter_startup_baseline",
            "value": 9.81203278493183,
            "unit": "iter/sec",
            "range": "stddev: 0.08876255685866698",
            "extra": "mean: 101.91568066666908 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_osgeo",
            "value": 3.0973111929737533,
            "unit": "iter/sec",
            "range": "stddev: 0.35313975836151057",
            "extra": "mean: 322.86068066666945 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_import.py::test_import_pyramids",
            "value": 1.0594531408503776,
            "unit": "iter/sec",
            "range": "stddev: 0.8411543985305837",
            "extra": "mean: 943.8831803333395 msec\nrounds: 3"
          },
          {
            "name": "tests/benchmarks/test_bench_memory.py::test_lazy_read_is_memory_bounded",
            "value": 7.3969819982430085,
            "unit": "iter/sec",
            "range": "stddev: 0.02974928956452726",
            "extra": "mean: 135.1902708750039 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_eager",
            "value": 31.80586909158763,
            "unit": "iter/sec",
            "range": "stddev: 0.005684741178905158",
            "extra": "mean: 31.440738095236988 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_read_array_lazy",
            "value": 15.904468474133331,
            "unit": "iter/sec",
            "range": "stddev: 0.018841163301010037",
            "extra": "mean: 62.87541150000564 msec\nrounds: 16"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_isel",
            "value": 22.378697436477065,
            "unit": "iter/sec",
            "range": "stddev: 0.027871873777289908",
            "extra": "mean: 44.68535323999731 msec\nrounds: 25"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_sel",
            "value": 31.53960706872974,
            "unit": "iter/sec",
            "range": "stddev: 0.009969655339855122",
            "extra": "mean: 31.70616545161274 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_netcdf.py::test_subset",
            "value": 136.8725299492039,
            "unit": "iter/sec",
            "range": "stddev: 0.0033189539514367644",
            "extra": "mean: 7.306067918603681 msec\nrounds: 86"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_from_array",
            "value": 83.46348132670528,
            "unit": "iter/sec",
            "range": "stddev: 0.0033742795354143873",
            "extra": "mean: 11.981287913041273 msec\nrounds: 23"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_full",
            "value": 231.93515066812262,
            "unit": "iter/sec",
            "range": "stddev: 0.0013628869101034147",
            "extra": "mean: 4.311550004901611 msec\nrounds: 204"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_bbox",
            "value": 261.5765465087853,
            "unit": "iter/sec",
            "range": "stddev: 0.0018453462983573988",
            "extra": "mean: 3.8229727142850476 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_array_decimated",
            "value": 4599.809110154944,
            "unit": "iter/sec",
            "range": "stddev: 0.00019407398338721742",
            "extra": "mean: 217.40032598142207 usec\nrounds: 408"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_read_file_from_disk",
            "value": 9.501339597670073,
            "unit": "iter/sec",
            "range": "stddev: 0.02549142585437344",
            "extra": "mean: 105.24831680000375 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_write_geotiff",
            "value": 4.395094209204635,
            "unit": "iter/sec",
            "range": "stddev: 0.006964749648665716",
            "extra": "mean: 227.52640840000709 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_to_cog",
            "value": 2.2846949650084643,
            "unit": "iter/sec",
            "range": "stddev: 0.07448764668059613",
            "extra": "mean: 437.6951914000017 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_full_read",
            "value": 11.877323085003798,
            "unit": "iter/sec",
            "range": "stddev: 0.007859179056369259",
            "extra": "mean: 84.19405558333182 msec\nrounds: 12"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_part_decimated",
            "value": 161.7680915518504,
            "unit": "iter/sec",
            "range": "stddev: 0.0012655448980139733",
            "extra": "mean: 6.181688801585923 msec\nrounds: 126"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_preview",
            "value": 180.2953788415754,
            "unit": "iter/sec",
            "range": "stddev: 0.00103369840443501",
            "extra": "mean: 5.546453860465801 msec\nrounds: 215"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_point",
            "value": 97.0977609676376,
            "unit": "iter/sec",
            "range": "stddev: 0.004896631066776868",
            "extra": "mean: 10.29889865671874 msec\nrounds: 67"
          },
          {
            "name": "tests/benchmarks/test_bench_raster_io.py::test_cog_read_tile",
            "value": 52.691583568075714,
            "unit": "iter/sec",
            "range": "stddev: 0.0031804560696630205",
            "extra": "mean: 18.978363000004247 msec\nrounds: 14"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_crop_bbox",
            "value": 36.33618172505394,
            "unit": "iter/sec",
            "range": "stddev: 0.00859710945985173",
            "extra": "mean: 27.52077825806601 msec\nrounds: 31"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_reproject_to_web_mercator",
            "value": 441.81246563015293,
            "unit": "iter/sec",
            "range": "stddev: 0.000921305288083575",
            "extra": "mean: 2.263403769229801 msec\nrounds: 13"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_resample_coarsen",
            "value": 9.79743097472012,
            "unit": "iter/sec",
            "range": "stddev: 0.03427087471664338",
            "extra": "mean: 102.06757287499713 msec\nrounds: 8"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_align_to_grid",
            "value": 5.090462393393576,
            "unit": "iter/sec",
            "range": "stddev: 0.03231452195689426",
            "extra": "mean: 196.44580840000003 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_spatial.py::test_warped_view_windowed_read",
            "value": 48.496095749766496,
            "unit": "iter/sec",
            "range": "stddev: 0.00403017480336673",
            "extra": "mean: 20.620216628568805 msec\nrounds: 35"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_to_polygons",
            "value": 0.49868104061015045,
            "unit": "iter/sec",
            "range": "stddev: 0.12480192812421877",
            "extra": "mean: 2.0052897916000005 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_contour",
            "value": 25.214402476783302,
            "unit": "iter/sec",
            "range": "stddev: 0.006394366995724982",
            "extra": "mean: 39.65987299999559 msec\nrounds: 21"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_sieve",
            "value": 113.083129057293,
            "unit": "iter/sec",
            "range": "stddev: 0.0034566333241275115",
            "extra": "mean: 8.843052083333802 msec\nrounds: 96"
          },
          {
            "name": "tests/benchmarks/test_bench_vectorize.py::test_proximity",
            "value": 197.65120593338426,
            "unit": "iter/sec",
            "range": "stddev: 0.0019917071991498335",
            "extra": "mean: 5.059417650793574 msec\nrounds: 252"
          }
        ]
      }
    ]
  }
}