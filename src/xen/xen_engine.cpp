// GRIMOIRE_XEN_ENGINE=1: grimoire-server serves Qwen3.8-Flash-Next on Xenithium's whole engine (its server, batch
// engine, qwen38 model over both cards in one process, its kernels; Xenithium is Apache-2.0, see
// third_party/xenithium/NOTICE), built into bin/libgrimoire_xen.so.  GRIMOIRE's command line maps onto Xenithium's
// settings; an XEN_* variable already set wins (Xenithium's docs/server-env.md lists them).
//   --model DIR      -> the served name (XEN_SERVED_NAME)
//   --host / --port  -> XEN_HOST / XEN_PORT
//   (--ctx is not mapped: Xenithium sizes its own KV pool and lends the rest to experts)
//   GRIMOIRE_XEN_MOE (Xenithium's W4A16 checkpoint) -> XEN_MODEL
//   GRIMOIRE_DFLASH_MODEL                           -> XEN_DRAFTER_MODEL
//   GRIMOIRE_MULTI_GPUS (cards)                      -> --tp
//   GRIMOIRE_XEN_ARGS_FILE: more of Xenithium's server options (whitespace separated; its start-server.sh
//   SERVE_DRY_RUN=1 prints the full set it uses), appended after the mapped ones
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int xen_server_main(int argc, char** argv);   // Xenithium tools/server/main.cpp, compiled with -Dmain=xen_server_main

extern "C" int grimoire_xen_engine_main(int argc, char** argv) {
    std::string name, host, port;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" || a == "-m") name = argv[++i];
        else if (a == "--host") host = argv[++i];
        else if (a == "--port") port = argv[++i];
    }
    const char* ck = std::getenv("GRIMOIRE_XEN_MOE");
    if (!ck || !*ck) {
        std::fprintf(stderr, "GRIMOIRE_XEN_ENGINE=1 needs GRIMOIRE_XEN_MOE=<Xenithium W4A16 checkpoint>\n");
        return 2;
    }
    std::vector<std::string> a = {argv[0], "--model", ck};
    if (!name.empty()) a.insert(a.end(), {"--served-model-name", name});
    if (!host.empty()) a.insert(a.end(), {"--host", host});
    if (!port.empty()) a.insert(a.end(), {"--port", port});
    if (const char* d = std::getenv("GRIMOIRE_DFLASH_MODEL")) a.insert(a.end(), {"--drafter-model", d});
    if (const char* g = std::getenv("GRIMOIRE_MULTI_GPUS")) a.insert(a.end(), {"--tp", g});
    if (const char* f = std::getenv("GRIMOIRE_XEN_ARGS_FILE")) {
        std::ifstream in(f);
        if (!in) { std::fprintf(stderr, "GRIMOIRE_XEN_ARGS_FILE %s: cannot read\n", f); return 2; }
        for (std::string t; in >> t;) a.push_back(t);
    }
    std::printf("GRIMOIRE: Qwen3.8-Flash-Next on Xenithium's engine (GRIMOIRE_XEN_ENGINE=1):");
    for (size_t i = 1; i < a.size(); ++i) std::printf(" %s", a[i].c_str());
    std::printf("\n");
    std::fflush(stdout);
    std::vector<char*> av;
    for (auto& t : a) av.push_back(t.data());
    av.push_back(nullptr);
    return xen_server_main(int(av.size()) - 1, av.data());
}
