add_executable(test_smoke test_smoke.cpp)
target_link_libraries(test_smoke PRIVATE edgevision_core)
add_test(NAME smoke_test COMMAND test_smoke)
