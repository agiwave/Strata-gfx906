// include/strata/muse_glimmer/engine.hpp - the Muse-Glimmer 1.5 (GGUF architecture `muse-glimmer`) engine.
#pragma once

namespace strata::muse_glimmer {

/// The command-line entry point (also called by `strata` when it sees a muse-glimmer model).
int run(int argc, char** argv);

}  // namespace strata::muse_glimmer
