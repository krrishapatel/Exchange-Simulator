# engine/bench/CMakeLists.txt
add_executable(bench_order_book bench_order_book.cpp)
target_link_libraries(bench_order_book PRIVATE engine benchmark::benchmark)

add_executable(bench_matching bench_matching.cpp)
target_link_libraries(bench_matching PRIVATE engine benchmark::benchmark)

# Replays a Nasdaq ITCH 5.0 file; see the README. Takes a data file, so it is
# built here but not run by ctest.
add_executable(replay_itch replay_itch.cpp)
target_link_libraries(replay_itch PRIVATE engine)
