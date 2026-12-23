# engine/tests/CMakeLists.txt
add_executable(engine_tests
    test_types.cpp
    test_node_pool.cpp
    test_book_fuzz.cpp
    test_no_alloc.cpp
    test_order_book.cpp
    test_matching_engine.cpp
    test_ioc_fok.cpp
    test_iceberg.cpp
    test_stop_orders.cpp
    test_pegged.cpp
    test_auction.cpp
    test_multi_asset.cpp
)
target_link_libraries(engine_tests PRIVATE engine GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(engine_tests)
