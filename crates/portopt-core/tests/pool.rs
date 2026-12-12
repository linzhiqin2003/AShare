use portopt_core::pool;
use std::sync::Arc;

#[test]
fn reuse_active_widths_and_release_inactive_ones() {
    // This integration test has its own process-local cache.
    let held = pool(2).unwrap();
    let weak = Arc::downgrade(&held);
    for _ in 0..20 {
        assert_eq!(pool(1).unwrap().current_num_threads(), 1);
        assert!(Arc::ptr_eq(&held, &pool(2).unwrap()));
    }
    for _ in 0..16 {
        pool(1).unwrap();
    }
    assert_eq!(held.install(rayon::current_num_threads), 2);
    drop(held);
    assert!(weak.upgrade().is_none());
    assert_eq!(pool(2).unwrap().current_num_threads(), 2);
}
