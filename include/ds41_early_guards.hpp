#pragma once
// ============================================================================
// include/ds41_early_guards.hpp — Fail-Fast Engine Switch Validation
// ============================================================================

#include <cstdlib>
#include <cstring>
#include <string>

namespace ds41::early_guards {

inline bool validate_early_switch_combinations(int /*world_size*/, std::string* err_out = nullptr) {
    const char* const ea_env = std::getenv("DS41_PAGE_KINDS_EXPERT_ADOPT");
    if (ea_env && ea_env[0] != '\0' && std::strcmp(ea_env, "0") != 0) {
        if (err_out) {
            *err_out =
                std::string("DS41_PAGE_KINDS_EXPERT_ADOPT='") + ea_env +
                "' is disabled in release builds; unset it or set 0.";
        }
        return false;
    }
    return true;
}

} // namespace ds41::early_guards
