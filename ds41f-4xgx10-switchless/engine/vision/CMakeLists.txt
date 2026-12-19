# Native vision tower encoder (ViT-32L + 3x3 aligner) as a static CUDA library.
# The parent engine CMakeLists adds this directory when present; include path is the
# engine root (${CMAKE_SOURCE_DIR}), so headers are included as "vision/vision.h".
add_library(dsv STATIC
  vision.cu
  vision_weights.cpp
)
target_include_directories(dsv PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(dsv PUBLIC dsk_kernels dsgb10_comm)

add_executable(bench_sp4 bench_sp4.cu)
target_link_libraries(bench_sp4 PRIVATE dsv)

# Optional self-contained test:
#   test_vision selftest [--layers 1] [--grid 6 6]
#   test_vision golden <manifest> <patches_bhf16.bin> <n_vit_h> <n_vit_w> <golden_rows_bhf16.bin>
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test_vision.cu)
  add_executable(test_vision test_vision.cu)
  target_link_libraries(test_vision PRIVATE dsv)
endif()
