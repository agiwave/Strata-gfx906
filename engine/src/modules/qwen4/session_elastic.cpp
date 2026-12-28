// src/core/session_elastic.cpp - 弹性 GDN VMM 状态已移除（Strata 只经 ACE 运行时分配显存）。
#include "session.hpp"

namespace strata::core {

void session_set_slot_gdn_elastic(bool) {}
bool session_slot_gdn_elastic() { return false; }
bool session_gdn_elastic_is_mapped(const SessionState&) { return true; }
int64_t session_gdn_elastic_need(const SessionState&) { return 0; }
bool session_gdn_elastic_ensure(SessionState&, const std::function<unsigned long long()>&, bool) { return true; }
int64_t session_gdn_elastic_shrink(SessionState&, const std::function<void(unsigned long long)>&) { return 0; }
void session_gdn_elastic_release(SessionState& s) { s.gdn_vmm_idx = -1; s.gdn_vmm_bytes = 0; }
uint64_t session_gdn_elastic_mapped_bytes(const SessionState&) { return 0; }
uint64_t session_slot_gdn_elastic_mapped_bytes() { return 0; }

}  // namespace strata::core
