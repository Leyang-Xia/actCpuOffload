#include "act_codec/pivco_bf16.hpp"
#include <cstdio>
#include <thread>
using namespace act_codec::pivco_bf16;
int main() {
  std::printf("hw_concurrency=%zu pool_resident=%zu pool_max_workers=%zu\n",
    std::thread::hardware_concurrency(), mt_pool_resident_threads(),
    mt_pool_resident_threads() + 1);
  // Warm default pool
  (void)mt_pool_empty_run(4, 2, 2);
  const int W=1, R=5;
  std::printf("EMPTY_DEFAULT_POOL,request=4,median_ns=%llu\n", (unsigned long long)mt_pool_empty_run(4, W, R));
  std::printf("EMPTY_DEFAULT_POOL,request=2,median_ns=%llu\n", (unsigned long long)mt_pool_empty_run(2, W, R));
  std::printf("EMPTY_DEFAULT_POOL,request=8,median_ns=%llu\n", (unsigned long long)mt_pool_empty_run(8, W, R));
  // Temporary pools: permanent N means max_workers=N+1 (caller + N)
  // For request=4 need permanent>=3 so max_workers>=4
  std::printf("EMPTY_SIZED_POOL,permanent=3,request=4,max_workers=4,median_ns=%llu\n",
    (unsigned long long)mt_pool_empty_run_sized(3, 4, W, R));
  std::printf("EMPTY_SIZED_POOL,permanent=7,request=4,max_workers=8,median_ns=%llu\n",
    (unsigned long long)mt_pool_empty_run_sized(7, 4, W, R));
  std::printf("EMPTY_SIZED_POOL,permanent=7,request=8,max_workers=8,median_ns=%llu\n",
    (unsigned long long)mt_pool_empty_run_sized(7, 8, W, R));
  std::printf("EMPTY_SIZED_POOL,permanent=3,request=2,max_workers=4,median_ns=%llu\n",
    (unsigned long long)mt_pool_empty_run_sized(3, 2, W, R));
  return 0;
}
