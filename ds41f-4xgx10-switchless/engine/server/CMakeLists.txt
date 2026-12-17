add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel dsv)

# CPU-only model checks. These never connect to a live engine or take the fleet lock.
add_executable(weave_model tests/weave_model.cpp)
add_executable(copy_resume_test tests/copy_resume_test.cpp)
foreach(test vision_lookup vision_disk vision_pager)
  add_executable(${test}_test tests/${test}_test.cpp)
  target_link_libraries(${test}_test PRIVATE pthread)
endforeach()
