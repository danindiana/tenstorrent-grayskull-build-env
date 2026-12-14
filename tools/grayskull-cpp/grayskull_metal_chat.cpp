// Standalone Native C++20 Grayskull (e150 / e75) Chat CLI — ZERO PYTHON RUNTIME!
// Links directly against Tenstorrent tt-metal (libtt_metal.so + _ttnn.so + libdevice.so).

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "grayskull_engine.hpp"

namespace {

std::atomic<bool> g_cancel_gen{false};
std::atomic<bool> g_in_gen{false};

void handle_sigint(int) {
    if (g_in_gen.load(std::memory_order_relaxed)) {
        g_cancel_gen.store(true, std::memory_order_relaxed);
    } else {
        auto _ = ::write(STDOUT_FILENO, "\n(Use /quit or Ctrl+D to exit cleanly)\n", 39);
        (void)_;
    }
}

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --board <e150|e75>         Physical Grayskull card (default: e150)\n"
        "  --model <tag|gguf>         qwen3:0.6b | qwen3:4b-q4_K_M | deepseek-r1:7b-qwen-distill-q8_0\n"
        "  --profile <bfp4_mlp|bfp8>  Weight profile (default: bfp4_mlp for 4B/7B, bfp8 for 0.6B)\n"
        "  --ctx <tokens>             Context window (default: 4096)\n"
        "  --temp <float>             Sampling temperature (0.0=greedy, default: 0.6)\n"
        "  --max-tokens <int>         Max new tokens per reply (default: 512)\n"
        "  --think <on|off|auto>      Chain-of-thought mode\n"
        "  --once <prompt>            Run one prompt, print stats, and exit\n"
        "  --verbose-metal            Show raw tt-metal stderr logs in terminal\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    std::string board = "e150";
    std::string model = "qwen3:4b-q4_K_M";
    std::string profile = "";
    uint32_t max_ctx = 4096;
    float temperature = 0.6f;
    uint32_t max_new_tokens = 512;
    int enable_thinking = -2;  // -2 = model default
    std::string once_prompt;
    bool verbose_metal = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--board") board = need("--board");
        else if (a == "--model") model = need("--model");
        else if (a == "--profile") profile = need("--profile");
        else if (a == "--ctx") max_ctx = static_cast<uint32_t>(std::stoul(need("--ctx")));
        else if (a == "--temp") temperature = std::stof(need("--temp"));
        else if (a == "--max-tokens") max_new_tokens = static_cast<uint32_t>(std::stoul(need("--max-tokens")));
        else if (a == "--think") {
            std::string v = need("--think");
            enable_thinking = (v == "on") ? 1 : (v == "off" ? 0 : -1);
        } else if (a == "--once") once_prompt = need("--once");
        else if (a == "--verbose-metal") verbose_metal = true;
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (profile.empty()) {
        profile = (model.find("0.6b") != std::string::npos) ? "bfp8" : "bfp4_mlp";
    }
    if (enable_thinking == -2) {
        enable_thinking = (model.find("deepseek") != std::string::npos) ? 1 : 0;
    }

    // Resolve repo root from executable path (<repo>/tools/grayskull-cpp/grayskull-metal-chat)
    std::filesystem::path exe_path = std::filesystem::canonical("/proc/self/exe");
    std::string repo_root = exe_path.parent_path().parent_path().parent_path().string();

    // Keep terminal pristine by routing tt-metal C++ loguru stdout/stderr to a viewable log file
    // while printing our chat UI cleanly on a dup'd original stdout FILE*!
    const std::string log_path = "/tmp/grayskull_metal_chat.log";
    FILE* ui_out = stdout;
    if (!verbose_metal) {
        int saved_out = ::dup(STDOUT_FILENO);
        ui_out = ::fdopen(saved_out, "w");
        int lfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (lfd >= 0) {
            ::dup2(lfd, STDOUT_FILENO);
            ::dup2(lfd, STDERR_FILENO);
            ::close(lfd);
        }
    }

    std::signal(SIGINT, handle_sigint);

    std::unique_ptr<gs_cpp::GrayskullLLMEngine> engine;
    auto load_engine = [&]() -> bool {
        if (engine) {
            engine->close();
            engine.reset();
        }
        std::fprintf(ui_out, "   Loading \033[1m%s\033[0m [%s] on Grayskull \033[1m%s\033[0m (ctx=%u) ...\n",
                     model.c_str(), profile.c_str(), board.c_str(), max_ctx);
        std::fflush(ui_out);
        try {
            engine = std::make_unique<gs_cpp::GrayskullLLMEngine>(board, model, profile, max_ctx, repo_root);
        } catch (const std::exception& ex) {
            std::fprintf(ui_out, "\033[1;31m[ERROR]\033[0m %s\n(Inspect %s for tt-metal logs)\n",
                         ex.what(), log_path.c_str());
            std::fflush(ui_out);
            return false;
        }
        std::fprintf(ui_out, "\033[1;32m● Ready in %.2fs\033[0m | %s (%u cores, %u DRAM banks) | arch=%s | layers=%u | D=%u | FFN=%u\n",
                     engine->load_time_s, board.c_str(), engine->compute_cores, engine->dram_banks,
                     engine->gguf->cfg.architecture.c_str(), engine->gguf->cfg.num_layers,
                     engine->gguf->cfg.hidden_size, engine->gguf->cfg.intermediate_size);
        std::fflush(ui_out);
        return true;
    };

    std::fprintf(ui_out, "\033[1;34m⚡ GRAYSKULL METAL CHAT (Native C++20 · Zero Python)\033[0m\n");
    if (!load_engine()) return 1;

    std::string system_prompt =
        "You are a helpful, concise, technically accurate AI assistant running natively in C++ on Tenstorrent Grayskull hardware.";
    std::vector<gs_cpp::ChatMessage> history;

    auto run_turn = [&](const std::string& user_msg) {
        history.push_back({"user", user_msg});
        std::vector<gs_cpp::ChatMessage> msgs;
        if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
        for (const auto& m : history) msgs.push_back(m);

        std::string prompt = engine->tokenizer->format_chat(msgs, true, enable_thinking);
        auto ids = engine->tokenizer->encode(prompt);

        std::fprintf(ui_out, "\n\033[1;32m◆ %s@%s>\033[0m ", model.c_str(), board.c_str());
        bool in_think = (engine->tokenizer->is_deepseek && enable_thinking == 1);
        if (in_think) std::fprintf(ui_out, "\033[36m[think] ");
        std::fflush(ui_out);

        g_cancel_gen.store(false);
        g_in_gen.store(true);
        std::string acc;
        auto stats = engine->generate_stream(
            ids, max_new_tokens, temperature, 20, 0.95f,
            [&](const std::string& delta, uint32_t, double) {
                acc += delta;
                if (in_think) {
                    auto end_pos = delta.find("</think>");
                    if (end_pos != std::string::npos) {
                        std::fprintf(ui_out, "%s\033[0m\n%s",
                                     delta.substr(0, end_pos).c_str(),
                                     delta.substr(end_pos + 8).c_str());
                        in_think = false;
                    } else {
                        std::fprintf(ui_out, "%s", delta.c_str());
                    }
                } else {
                    std::fprintf(ui_out, "%s", delta.c_str());
                }
                std::fflush(ui_out);
            },
            g_cancel_gen);
        g_in_gen.store(false);
        if (in_think) std::fprintf(ui_out, "\033[0m");

        std::fprintf(ui_out, "\n\033[90m[C++ tt-metal · prefill %ut in %.0fms (%.0f t/s) · decode %ut @ %.2f t/s (%.1f ms/t) · total %.2fs%s]\033[0m\n",
                     stats.prompt_tokens, stats.prefill_ms, stats.prefill_tok_s,
                     stats.completion_tokens, stats.decode_tok_s,
                     stats.completion_tokens > 1 ? (stats.decode_ms / double(stats.completion_tokens - 1)) : stats.decode_ms,
                     stats.total_ms / 1000.0,
                     stats.cancelled ? " · cancelled" : "");
        std::fflush(ui_out);
        history.push_back({"assistant", stats.text});
    };

    if (!once_prompt.empty()) {
        run_turn(once_prompt);
        engine->close();
        return 0;
    }

    std::fprintf(ui_out, "Commands: /model <tag>  /board <e150|e75>  /clear  /think <on|off|auto>  /temp <f>  /max <n>  /system <txt>  /logs  /help  /quit  (Ctrl+C cancels gen)\n");
    std::fflush(ui_out);
    std::string line;
    while (true) {
        std::fprintf(ui_out, "\n\033[1;36mYou>\033[0m ");
        std::fflush(ui_out);
        if (!std::getline(std::cin, line)) {
            std::fprintf(ui_out, "\n");
            break;
        }
        auto ltrim = line.find_first_not_of(" \t\r\n");
        if (ltrim == std::string::npos) continue;
        line = line.substr(ltrim);
        auto rtrim = line.find_last_not_of(" \t\r\n");
        line = line.substr(0, rtrim + 1);

        if (line == "/quit" || line == "/exit" || line == "/q") break;
        if (line == "/clear") {
            history.clear();
            std::fprintf(ui_out, "\033[33m[History cleared — weights stay hot on Grayskull]\033[0m\n");
            continue;
        }
        if (line == "/help") {
            std::fprintf(ui_out, "  /model qwen3:0.6b|qwen3:4b-q4_K_M|deepseek-r1:7b-qwen-distill-q8_0\n"
                                 "  /board e150|e75 | /clear | /think on|off|auto | /temp <0..2> | /max <n> | /system <prompt> | /logs | /quit\n");
            continue;
        }
        if (line.rfind("/model ", 0) == 0) {
            std::string nm = line.substr(7);
            std::string np = (nm.find("0.6b") != std::string::npos) ? "bfp8" : "bfp4_mlp";
            std::string prev_m = model, prev_p = profile;
            model = nm;
            profile = np;
            enable_thinking = (model.find("deepseek") != std::string::npos) ? 1 : 0;
            history.clear();
            if (!load_engine()) {
                model = prev_m;
                profile = prev_p;
                load_engine();
            }
            continue;
        }
        if (line.rfind("/board ", 0) == 0) {
            std::string nb = line.substr(7);
            if (nb != "e150" && nb != "e75") {
                std::fprintf(ui_out, "\033[33m[Use /board e150 or /board e75]\033[0m\n");
                continue;
            }
            std::string prev_b = board;
            board = nb;
            history.clear();
            if (!load_engine()) {
                board = prev_b;
                load_engine();
            }
            continue;
        }
        if (line == "/logs") {
            std::ifstream lf(log_path);
            std::vector<std::string> tail;
            std::string ll;
            while (std::getline(lf, ll)) {
                tail.push_back(ll);
                if (tail.size() > 30) tail.erase(tail.begin());
            }
            for (const auto& s : tail) std::fprintf(ui_out, "  \033[90m%s\033[0m\n", s.c_str());
            continue;
        }
        if (line.rfind("/think ", 0) == 0) {
            std::string v = line.substr(7);
            enable_thinking = (v == "on") ? 1 : (v == "off" ? 0 : -1);
            std::fprintf(ui_out, "\033[33m[Thinking=%d]\033[0m\n", enable_thinking);
            continue;
        }
        if (line.rfind("/temp ", 0) == 0) {
            temperature = std::stof(line.substr(6));
            std::fprintf(ui_out, "\033[33m[Temperature=%.2f]\033[0m\n", temperature);
            continue;
        }
        if (line.rfind("/max ", 0) == 0) {
            max_new_tokens = static_cast<uint32_t>(std::stoul(line.substr(5)));
            std::fprintf(ui_out, "\033[33m[Max tokens=%u]\033[0m\n", max_new_tokens);
            continue;
        }
        if (line.rfind("/system ", 0) == 0) {
            system_prompt = line.substr(8);
            std::fprintf(ui_out, "\033[33m[System prompt updated]\033[0m\n");
            continue;
        }
        run_turn(line);
    }

    engine->close();
    return 0;
}
