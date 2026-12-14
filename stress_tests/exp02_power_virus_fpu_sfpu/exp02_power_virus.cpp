// SPDX-License-Identifier: Apache-2.0
// Exp 02: Dual-Engine "Power Virus" (FPU + SFPU + NoC/DRAM) & Rapid dI/dt Step-Response
// Compares 4 all-core compute/power regimes on Grayskull e150 (108c) and e75 (88c):
//   1. mxu_lofi          (Pure Matrix Engine LoFi)
//   2. mxu_hifi4         (Pure Matrix Engine HiFi4)
//   3. sfpu_vector       (Pure SFPU Vector Engine: exp + gelu + sqrt)
//   4. power_virus_full  (Simultaneous MXU HiFi4 + SFPU + BRISC/NCRISC DRAM/NoC DMA)
// Followed by 20 Hz dI/dt rapid load-step transient test (6 cycles x 2s idle <-> 2s virus).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
#include <sys/file.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/command_queue.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device_impl.hpp>
#include <tt-metalium/host_api.hpp>

namespace fs = std::filesystem;
using namespace tt;
using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace {

std::string read_str(const fs::path& p) {
    std::ifstream ifs(p);
    std::string s;
    if (ifs) std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}
long long read_ll(const fs::path& p, long long fb = 0) {
    auto s = read_str(p);
    if (s.empty()) return fb;
    try { return std::stoll(s); } catch (...) { return fb; }
}
long long read_aer(const fs::path& p) {
    std::ifstream ifs(p);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("TOTAL_ERR_", 0) == 0) {
            auto pos = line.find(' ');
            if (pos != std::string::npos) {
                try { return std::stoll(line.substr(pos + 1)); } catch (...) { return 0; }
            }
        }
    }
    return 0;
}

struct Sample {
    double elapsed_s = 0, temp_c = 0, power_w = 0, curr_a = 0, vcore_v = 0, aiclk = 0;
    long long aer = 0;
};

class FastTelemetry {
public:
    FastTelemetry(int dev_id, const fs::path& csv_path, int period_ms = 50)
        : period_ms_(period_ms), t0_(Clock::now()) {
        sysfs_ = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(dev_id));
        pci_ = fs::canonical(sysfs_ / "device");
        card_ = read_str(sysfs_ / "tt_card_type");
        if (fs::exists(pci_ / "hwmon")) {
            for (auto& e : fs::directory_iterator(pci_ / "hwmon")) {
                if (e.path().filename().string().rfind("hwmon", 0) == 0) { hwmon_ = e.path(); break; }
            }
        }
        csv_.open(csv_path);
        csv_ << "elapsed_s,phase,card_type,temp_c,power_w,curr_a,vcore_v,aiclk_mhz,aer_total\n";
    }
    ~FastTelemetry() { stop(); }
    const std::string& card() const { return card_; }
    bool tripped() const { return tripped_.load(); }

    Sample read_now() const {
        Sample s;
        s.elapsed_s = std::chrono::duration<double>(Clock::now() - t0_).count();
        s.temp_c = read_ll(hwmon_ / "temp1_input") / 1000.0;
        s.power_w = read_ll(hwmon_ / "power1_input") / 1e6;
        s.curr_a = read_ll(hwmon_ / "curr1_input") / 1000.0;
        s.vcore_v = read_ll(hwmon_ / "in0_input") / 1000.0;
        s.aiclk = static_cast<double>(read_ll(sysfs_ / "tt_aiclk"));
        s.aer = read_aer(pci_ / "aer_dev_correctable") + read_aer(pci_ / "aer_dev_nonfatal") + read_aer(pci_ / "aer_dev_fatal");
        return s;
    }

    void start() {
        running_.store(true);
        th_ = std::thread([this]() {
            while (running_.load()) {
                Sample s = read_now();
                if (s.temp_c >= 73.0) tripped_.store(true);
                std::string ph;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ph = phase_;
                    samples_.push_back(s);
                }
                csv_ << std::fixed << std::setprecision(3) << s.elapsed_s << "," << ph << "," << card_ << ","
                     << std::setprecision(2) << s.temp_c << "," << s.power_w << "," << s.curr_a << ","
                     << std::setprecision(4) << s.vcore_v << "," << std::setprecision(1) << s.aiclk << ","
                     << s.aer << "\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(period_ms_));
            }
            csv_.flush();
        });
    }

    void stop() {
        if (running_.exchange(false)) { if (th_.joinable()) th_.join(); }
        if (csv_.is_open()) csv_.close();
    }

    void set_phase(const std::string& p) {
        std::lock_guard<std::mutex> lk(mu_);
        phase_ = p;
    }

    size_t mark() const {
        std::lock_guard<std::mutex> lk(mu_);
        return samples_.size();
    }

    struct Stats {
        double avg_w = 0, peak_w = 0, avg_a = 0, peak_a = 0, avg_v = 0, min_v = 99, max_v = 0;
        double avg_t = 0, peak_t = 0, avg_clk = 0, min_clk = 9999, max_clk = 0;
        double max_didt_as = 0;
        long long aer_delta = 0;
    };

    Stats stats_since(size_t idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats st;
        if (idx >= samples_.size()) return st;
        size_t n = samples_.size() - idx;
        for (size_t i = idx; i < samples_.size(); ++i) {
            const auto& s = samples_[i];
            st.avg_w += s.power_w; st.peak_w = std::max(st.peak_w, s.power_w);
            st.avg_a += s.curr_a;  st.peak_a = std::max(st.peak_a, s.curr_a);
            st.avg_v += s.vcore_v; st.min_v = std::min(st.min_v, s.vcore_v); st.max_v = std::max(st.max_v, s.vcore_v);
            st.avg_t += s.temp_c;  st.peak_t = std::max(st.peak_t, s.temp_c);
            st.avg_clk += s.aiclk; st.min_clk = std::min(st.min_clk, s.aiclk); st.max_clk = std::max(st.max_clk, s.aiclk);
            if (i > idx) {
                double dt = std::max(samples_[i].elapsed_s - samples_[i - 1].elapsed_s, 1e-3);
                double didt = std::fabs(samples_[i].curr_a - samples_[i - 1].curr_a) / dt;
                st.max_didt_as = std::max(st.max_didt_as, didt);
            }
        }
        st.avg_w /= n; st.avg_a /= n; st.avg_v /= n; st.avg_t /= n; st.avg_clk /= n;
        st.aer_delta = samples_.back().aer - samples_[idx].aer;
        return st;
    }

private:
    int period_ms_;
    fs::path sysfs_, pci_, hwmon_;
    std::string card_;
    Clock::time_point t0_;
    std::atomic<bool> running_{false}, tripped_{false};
    mutable std::mutex mu_;
    std::string phase_ = "init";
    std::vector<Sample> samples_;
    std::ofstream csv_;
    std::thread th_;
};

Program build_program(
    IDevice* dev,
    const fs::path& reader_src,
    const fs::path& compute_src,
    const fs::path& writer_src,
    MathFidelity fid,
    std::shared_ptr<Buffer> s0,
    std::shared_ptr<Buffer> s1,
    std::shared_ptr<Buffer> dst,
    uint32_t outer_iters,
    uint32_t inner_k,
    uint32_t dram_iters,
    uint32_t buf_tiles) {
    auto g = dev->compute_with_storage_grid_size();
    CoreRange full({0, 0}, {g.x - 1, g.y - 1});
    constexpr uint32_t tb = 2048;

    Program prog;
    for (auto idx : {CBIndex::c_0, CBIndex::c_1, CBIndex::c_2, CBIndex::c_16}) {
        CircularBufferConfig cfg =
            CircularBufferConfig(2 * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb);
        CreateCircularBuffer(prog, full, cfg);
    }

    auto rid = CreateKernel(prog, reader_src.string(), full,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto wid = CreateKernel(prog, writer_src.string(), full,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    auto cid = CreateKernel(prog, compute_src.string(), full,
        ComputeConfig{.math_fidelity = fid, .fp32_dest_acc_en = false, .math_approx_mode = false});

    uint32_t idx = 0;
    for (uint32_t y = 0; y < g.y; ++y) {
        for (uint32_t x = 0; x < g.x; ++x) {
            CoreCoord c{x, y};
            SetRuntimeArgs(prog, rid, c, {s0->address(), s1->address(), dram_iters, idx, buf_tiles});
            SetRuntimeArgs(prog, cid, c, {outer_iters, inner_k});
            SetRuntimeArgs(prog, wid, c, {dst->address(), idx, dram_iters, buf_tiles});
            ++idx;
        }
    }
    return prog;
}

}  // namespace

int main(int argc, char** argv) {
    int dev_id = 0;
    fs::path out_dir = "data";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) dev_id = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    int lock_fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "ERROR: UMD lock busy!\n");
        return 1;
    }
    fs::create_directories(out_dir);

    IDevice* dev = CreateDevice(dev_id);
    auto g = dev->compute_with_storage_grid_size();
    uint32_t cores = g.x * g.y;
    CommandQueue& cq = dev->command_queue();

    fs::path tel_tmp = out_dir / ("telemetry_tmp_dev" + std::to_string(dev_id) + ".csv");
    FastTelemetry telem(dev_id, tel_tmp, 50);  // 20 Hz!
    const std::string card = telem.card();
    telem.start();

    std::printf("=== EXP 02: Dual-Engine Power Virus & 20 Hz dI/dt Transient on %s (%u cores) ===\n",
                card.c_str(), cores);

    constexpr uint32_t buf_tiles = 4096;  // 8 MiB per buffer
    constexpr uint32_t tb = 2048;
    auto s0 = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb * buf_tiles, .page_size = tb, .buffer_type = BufferType::DRAM});
    auto s1 = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb * buf_tiles, .page_size = tb, .buffer_type = BufferType::DRAM});
    auto dst = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb * buf_tiles, .page_size = tb, .buffer_type = BufferType::DRAM});
    std::vector<bfloat16> init_v(buf_tiles * 1024, bfloat16(0.25f));
    EnqueueWriteBuffer(cq, s0, init_v.data(), false);
    EnqueueWriteBuffer(cq, s1, init_v.data(), true);

    fs::path kdir = fs::current_path() / "kernels";
    fs::path kbase = fs::path("../per_core_saturation/kernels");

    auto p_lofi  = build_program(dev, kdir / "reader_virus.cpp", kbase / "compute_fpu_saturate.cpp", kdir / "writer_virus.cpp",
                                 MathFidelity::LoFi, s0, s1, dst, 64, 64, 0, buf_tiles);
    auto p_hifi  = build_program(dev, kdir / "reader_virus.cpp", kbase / "compute_fpu_saturate.cpp", kdir / "writer_virus.cpp",
                                 MathFidelity::HiFi4, s0, s1, dst, 24, 64, 0, buf_tiles);
    auto p_sfpu  = build_program(dev, kdir / "reader_virus.cpp", kdir / "compute_sfpu_only.cpp", kdir / "writer_virus.cpp",
                                 MathFidelity::HiFi4, s0, s1, dst, 16, 32, 0, buf_tiles);
    auto p_virus = build_program(dev, kdir / "reader_virus.cpp", kdir / "compute_power_virus.cpp", kdir / "writer_virus.cpp",
                                 MathFidelity::HiFi4, s0, s1, dst, 16, 32, 256, buf_tiles);

    std::ofstream sum_csv(out_dir / ("profiles_" + card + ".csv"));
    sum_csv << "card_type,profile,duration_s,launches,avg_power_w,peak_power_w,avg_curr_a,peak_curr_a,"
               "avg_vcore_v,min_vcore_v,max_vcore_v,vcore_droop_mv,avg_temp_c,peak_temp_c,"
               "avg_aiclk_mhz,min_aiclk_mhz,max_aiclk_mhz,max_didt_as,aer_delta\n";

    auto run_profile = [&](const std::string& name, Program& prog, double secs) {
        telem.set_phase("profile_" + name);
        // Warmup 1 launch to compile JIT before measurement
        EnqueueProgram(cq, prog, false);
        Finish(cq);

        size_t m0 = telem.mark();
        auto t0 = Clock::now();
        int launches = 0;
        while (std::chrono::duration<double>(Clock::now() - t0).count() < secs && !telem.tripped()) {
            for (int r = 0; r < 3; ++r) EnqueueProgram(cq, prog, false);
            Finish(cq);
            launches += 3;
        }
        double dur = std::chrono::duration<double>(Clock::now() - t0).count();
        auto st = telem.stats_since(m0);
        double droop_mv = (st.max_v - st.min_v) * 1000.0;

        std::printf("  [%-16s] avg=%5.1fW peak=%5.1fW | peak=%5.1fA | Vcore=%.3fV (droop %.1fmV) | "
                    "T_pk=%.1fC | clk=%.0f-%.0fMHz | dI/dt=%.0f A/s | AER=%lld\n",
                    name.c_str(), st.avg_w, st.peak_w, st.peak_a, st.avg_v, droop_mv,
                    st.peak_t, st.min_clk, st.max_clk, st.max_didt_as, st.aer_delta);
        std::fflush(stdout);

        sum_csv << card << "," << name << "," << std::fixed << std::setprecision(2) << dur << "," << launches << ","
                << st.avg_w << "," << st.peak_w << "," << st.avg_a << "," << st.peak_a << ","
                << std::setprecision(4) << st.avg_v << "," << st.min_v << "," << st.max_v << ","
                << std::setprecision(1) << droop_mv << ","
                << std::setprecision(2) << st.avg_t << "," << st.peak_t << ","
                << std::setprecision(1) << st.avg_clk << "," << st.min_clk << "," << st.max_clk << ","
                << st.max_didt_as << "," << st.aer_delta << "\n";
    };

    run_profile("mxu_lofi", p_lofi, 12.0);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    run_profile("mxu_hifi4", p_hifi, 12.0);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    run_profile("sfpu_vector", p_sfpu, 12.0);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    run_profile("power_virus_full", p_virus, 15.0);

    // Rapid dI/dt Step-Response: 6 cycles of 2s idle <-> 2s full power virus
    std::printf("\n  [dI/dt Step Response] 6 cycles x (2.0 s Idle <-> 2.0 s Full Power Virus) @ 20 Hz...\n");
    std::fflush(stdout);
    size_t step_m0 = telem.mark();
    for (int cyc = 1; cyc <= 6 && !telem.tripped(); ++cyc) {
        telem.set_phase("step_idle_" + std::to_string(cyc));
        std::this_thread::sleep_for(std::chrono::seconds(2));
        telem.set_phase("step_virus_" + std::to_string(cyc));
        auto t0 = Clock::now();
        while (std::chrono::duration<double>(Clock::now() - t0).count() < 2.0 && !telem.tripped()) {
            EnqueueProgram(cq, p_virus, false);
            EnqueueProgram(cq, p_virus, false);
            Finish(cq);
        }
    }
    auto step_st = telem.stats_since(step_m0);
    double step_droop = (step_st.max_v - step_st.min_v) * 1000.0;
    std::printf("  [dI/dt Summary] peak=%.1fW %.1fA | Vcore=%.3f-%.3fV (span %.1fmV) | max dI/dt=%.0f A/s | AER=%lld\n",
                step_st.peak_w, step_st.peak_a, step_st.min_v, step_st.max_v, step_droop, step_st.max_didt_as, step_st.aer_delta);
    sum_csv << card << ",didt_step_6x2s,24.00,0,"
            << std::fixed << std::setprecision(2) << step_st.avg_w << "," << step_st.peak_w << ","
            << step_st.avg_a << "," << step_st.peak_a << ","
            << std::setprecision(4) << step_st.avg_v << "," << step_st.min_v << "," << step_st.max_v << ","
            << std::setprecision(1) << step_droop << ","
            << std::setprecision(2) << step_st.avg_t << "," << step_st.peak_t << ","
            << std::setprecision(1) << step_st.avg_clk << "," << step_st.min_clk << "," << step_st.max_clk << ","
            << step_st.max_didt_as << "," << step_st.aer_delta << "\n";
    sum_csv.close();

    telem.stop();
    std::error_code ec;
    fs::rename(tel_tmp, out_dir / ("telemetry_20hz_" + card + ".csv"), ec);

    CloseDevice(dev);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("=== EXP 02 (%s) COMPLETE ===\n", card.c_str());
    return 0;
}
