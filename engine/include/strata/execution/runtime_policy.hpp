#pragma once
#include "strata/execution/numerical_contract.hpp"
#include "strata/memory/placement.hpp"
#include "strata/scheduler/admission.hpp"
#include "strata/operations/selector.hpp"
#include "strata/operations/prefill.hpp"
#include "strata/operations/prepared_prefill.hpp"
#include "strata/operations/prefill_schedule.hpp"
#include <memory>
#include <optional>
#include <atomic>
#include <string>
#include <cmath>
#include <cstring>
namespace strata::execution {
struct SpecPolicy {
    std::optional<int> lookup_skip, shadow_skip;
    std::optional<bool> copy;
    float confidence=0, stochastic=0;
    std::string proposers;
    bool counts=false;
    bool valid() const noexcept {
        const auto& list=proposers;
        return (list.empty() || list=="0" || list=="record" || list=="verbatim" || list=="resume" ||
                list=="record,verbatim" || list=="verbatim,record" || list=="record,verbatim,resume" ||
                list=="record,verbatim,resume8" || list=="record,verbatim,resume-auto") &&
               confidence>=0 && confidence<=1 && stochastic>=0 && stochastic<=1;
    }
};
struct RuntimePolicy {
    operations::SelectorOp selector;
    operations::PrefillOp prefill;
    operations::PreparedPrefill prepared;
    memory::KvFormat kv_format() const noexcept { return prepared.kv; }
    memory::PlacementPolicy memory;
    scheduler::AdmissionPlan admission;
    SpecPolicy spec;
    bool dense_off=false;
    operations::PrefillSchedule schedule{};
    bool paired_q8=false;
    bool valid(Quality exact,int width,const memory::Placement& facts,int64_t fixed_chunk=0) const noexcept {
        if(width<=0 || !spec.valid() || !memory.valid(facts))return false;
        if(!prepared.valid() || kv_format()!=memory.kv ||
           (exact==Quality::bounded_drift)==prepared.exact()) return false;
        if(exact!=Quality::unchecked && (admission.allow_new_cut ||
            (admission.allow_clone && !admission.aligned(fixed_chunk))))return false;
        return prefill.depth>0 && prefill.depth<=256 && selector.min_blocks>=-1;
    }
};
// Named runtime policy presets.  A preset only supplies the baseline fields;
// environment values still overlay them in RuntimeConfig::resolve.
enum class PolicyPreset { Default, V026 };

inline constexpr const char* policy_preset_name(PolicyPreset preset) noexcept {
    return preset == PolicyPreset::V026 ? "026" : "default";
}

inline PolicyPreset policy_preset_from(const char* defaults) noexcept {
    return defaults != nullptr && std::strcmp(defaults, "026") == 0
        ? PolicyPreset::V026 : PolicyPreset::Default;
}

/// 一个命名 preset 的全部规则表默认值：selector/prefill/schedule/memory/spec 等不再各自散落默认值，
/// RuntimeConfig::resolve 只在 preset 之上叠加环境变量覆盖。
struct PolicyPresetProfile {
    PolicyPreset kind = PolicyPreset::Default;
    operations::SelectorOp selector{};
    operations::PrefillOp prefill{};
    operations::PrefillSchedule schedule{};
    memory::PlacementPolicy memory{};
    SpecPolicy spec{};
    bool dense_off = false;
    bool paired_q8 = false;
};

inline PolicyPresetProfile policy_preset_profile(PolicyPreset preset) {
    PolicyPresetProfile profile;
    profile.kind = preset;
    if (preset == PolicyPreset::V026) {
        profile.selector.sm70_perf = false;
    }
    return profile;
}

inline RuntimePolicy runtime_policy_preset(PolicyPreset preset) {
    const PolicyPresetProfile profile = policy_preset_profile(preset);
    RuntimePolicy p{};
    p.selector = profile.selector;
    p.prefill = profile.prefill;
    p.schedule = profile.schedule;
    p.memory = profile.memory;
    p.spec = profile.spec;
    p.dense_off = profile.dense_off;
    p.paired_q8 = profile.paired_q8;
    return p;
}

// Transitional access for legacy draft readers only. The process binding lives
// from startup until worker join. Tests may shadow it on one thread, including
// nested scopes. Direct launches use the immutable configuration of their owner.
class PolicyBinding {
    inline static std::atomic<const RuntimePolicy*> serving{nullptr};
    inline static thread_local const RuntimePolicy* local=nullptr;
public:
    class Process {
        const RuntimePolicy owned;
        bool installed=false;
    public:
        explicit Process(const RuntimePolicy& policy):owned(policy){
            const RuntimePolicy* empty=nullptr;
            installed=serving.compare_exchange_strong(empty,&owned);
        }
        Process(const Process&)=delete;
        Process& operator=(const Process&)=delete;
        ~Process(){ if(installed)serving.store(nullptr); }
        explicit operator bool()const noexcept{return installed;}
    };
    class Scope {
        const RuntimePolicy owned;
        const RuntimePolicy* previous;
    public:
        explicit Scope(const RuntimePolicy& policy):owned(policy),previous(local){local=&owned;}
        Scope(const Scope&)=delete;
        Scope& operator=(const Scope&)=delete;
        ~Scope(){local=previous;}
    };
    static const RuntimePolicy* current() noexcept {
        return local?local:serving.load();
    }
    static const RuntimePolicy& get() noexcept {
        static const RuntimePolicy defaults{};
        auto* p=current();
        return p?*p:defaults;
    }
};
}
