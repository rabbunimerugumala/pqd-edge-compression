# Multi-seed run: all 55 models (11 variants x seeds 42-46). For the original seed-42 run (and the energy run)
# replace "models_multiseed.cc" by "models.cc" below.
idf_component_register(SRCS "main.cc" "models_multiseed.cc" "testdata.cc" INCLUDE_DIRS ".")
