// fpr_launch: standalone pure-C++20 process supervisor for the FPR-CSCS serving stack.
//
// Replaces `vllm serve` process management completely:
//   1. Creates two bound AF_UNIX listening sockets (in.sock, out.sock) for ZMQ IPC (ZMQ_USE_FD).
//   2. Writes a 0600 args-json file for frontend_cxx (including API keys parsed from AUTH_CONFIG
//      YAML without ever putting keys on argv or in logs, plus TLS/model/parser config).
//   3. Spawns `frontend_cxx` directly with --port/--host/--ssl-*/--input-listener-fd/--output-listener-fd.
//   4. Spawns the engine core directly with FPR_IPC_IN / FPR_IPC_OUT (no vllm CLI / API / Ray).
//   5. Supervises both children, forwards SIGTERM/SIGINT cleanly, and unlinks temp files on exit.
#include <fcntl.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::atomic<int> g_sig{0};
void on_sig(int s) { g_sig.store(s); }

void log_msg(const std::string& s) {
  std::fprintf(stderr, "[fpr_launch] %s\n", s.c_str());
  std::fflush(stderr);
}

std::string env_or(const char* k, const std::string& def = "") {
  const char* v = std::getenv(k);
  return (v && *v) ? std::string(v) : def;
}

std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o += buf;
        } else {
          o.push_back(static_cast<char>(c));
        }
    }
  }
  return o;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

std::string unquote(const std::string& s) {
  if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

// Parse vLLM-compatible auth YAML (api-key / api_key scalar or list) without exposing keys in logs.
std::vector<std::string> parse_auth_yaml(const std::string& path) {
  std::vector<std::string> keys;
  std::ifstream f(path);
  if (!f.is_open()) return keys;
  bool in_list = false;
  std::string line;
  while (std::getline(f, line)) {
    // Strip comments (outside quotes, simple scan)
    bool in_s = false, in_d = false;
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '\'' && !in_d) in_s = !in_s;
      else if (line[i] == '"' && !in_s) in_d = !in_d;
      else if (line[i] == '#' && !in_s && !in_d) {
        line.resize(i);
        break;
      }
    }
    std::string t = trim(line);
    if (t.empty()) continue;
    if (t.rfind("api-key:", 0) == 0 || t.rfind("api_key:", 0) == 0 || t.rfind("api-keys:", 0) == 0 ||
        t.rfind("api_keys:", 0) == 0) {
      size_t col = t.find(':');
      std::string rest = trim(t.substr(col + 1));
      if (rest.empty()) {
        in_list = true;
      } else if (rest.front() == '[' && rest.back() == ']') {
        std::string inner = rest.substr(1, rest.size() - 2);
        std::stringstream ss(inner);
        std::string item;
        while (std::getline(ss, item, ',')) {
          std::string v = unquote(trim(item));
          if (!v.empty()) keys.push_back(v);
        }
        in_list = false;
      } else {
        std::string v = unquote(rest);
        if (!v.empty()) keys.push_back(v);
        in_list = false;
      }
      continue;
    }
    if (in_list) {
      if (t[0] == '-') {
        std::string v = unquote(trim(t.substr(1)));
        if (!v.empty()) keys.push_back(v);
      } else {
        in_list = false;
      }
    }
  }
  return keys;
}

int make_unix_listener(const std::string& path) {
  ::unlink(path.c_str());
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    log_msg("socket(AF_UNIX) failed: " + std::string(std::strerror(errno)));
    return -1;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof(addr.sun_path)) {
    log_msg("AF_UNIX path too long: " + path);
    ::close(fd);
    return -1;
  }
  std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    log_msg("bind(" + path + ") failed: " + std::string(std::strerror(errno)));
    ::close(fd);
    return -1;
  }
  if (::listen(fd, 16) != 0) {
    log_msg("listen(" + path + ") failed: " + std::string(std::strerror(errno)));
    ::close(fd);
    return -1;
  }
  // Ensure FD is inherited across exec by frontend_cxx
  int flags = ::fcntl(fd, F_GETFD);
  if (flags >= 0) ::fcntl(fd, F_SETFD, flags & ~FD_CLOEXEC);
  return fd;
}

std::string build_args_json(const std::string& model, const std::string& served_name,
                            int64_t max_model_len, int spec_k,
                            const std::vector<std::string>& api_keys,
                            const std::string& ssl_cert, const std::string& ssl_key,
                            bool responses_store) {
  std::ostringstream o;
  o << "{";
  o << "\"model\":\"" << json_escape(model) << "\",";
  o << "\"served_model_name\":[\"" << json_escape(served_name) << "\"],";
  o << "\"max_model_len\":" << max_model_len << ",";
  o << "\"enable_prompt_tokens_details\":true,";
  o << "\"enable_auto_tool_choice\":true,";
  o << "\"tool_call_parser\":\"deepseek_v41\",";
  o << "\"reasoning_parser\":\"deepseek_v41\",";
  o << "\"speculative_config\":{\"method\":\"dspark\",\"num_speculative_tokens\":" << spec_k << "},";
  if (responses_store) {
    o << "\"middleware\":[\"adapter.responses_store.BoundedStore\"],";
  }
  if (!api_keys.empty()) {
    o << "\"api_key\":[";
    for (size_t i = 0; i < api_keys.size(); ++i) {
      if (i) o << ",";
      o << "\"" << json_escape(api_keys[i]) << "\"";
    }
    o << "],";
  }
  if (!ssl_cert.empty()) o << "\"ssl_certfile\":\"" << json_escape(ssl_cert) << "\",";
  if (!ssl_key.empty()) o << "\"ssl_keyfile\":\"" << json_escape(ssl_key) << "\",";
  o << "\"disable_log_stats\":false";
  o << "}";
  return o.str();
}

}  // namespace

int main(int argc, char** argv) {
  std::string frontend_bin = env_or("FRONTEND_BIN");
  std::string model = env_or("MODEL", env_or("DS41H_MODEL_DIR"));
  std::string served_name = env_or("SERVED_MODEL_NAME", "deepseek-v41-flash-h200");
  std::string host = env_or("HOST", "0.0.0.0");
  int port = std::atoi(env_or("PORT", "8000").c_str());
  int64_t max_model_len = std::atoll(env_or("MAX_MODEL_LEN", "655360").c_str());
  int spec_k = std::atoi(env_or("FPR_SPEC_K", "3").c_str());
  std::string tls_dir = env_or("TLS_DIR");
  std::string ssl_cert = env_or("SSL_CERTFILE", tls_dir.empty() ? "" : tls_dir + "/server.crt");
  std::string ssl_key = env_or("SSL_KEYFILE", tls_dir.empty() ? "" : tls_dir + "/server.key");
  std::string auth_cfg = env_or("AUTH_CONFIG");
  std::string run_dir = env_or("DS41H_RUN", "/tmp");
  bool responses_store = env_or("RESPONSES_STORE", "1") != "0";

  // CLI: fpr_launch [options] -- <engine_cmd> [engine_args...]
  std::vector<std::string> engine_cmd;
  bool in_engine = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (in_engine) {
      engine_cmd.push_back(a);
      continue;
    }
    if (a == "--") {
      in_engine = true;
    } else if (a == "--frontend" && i + 1 < argc) {
      frontend_bin = argv[++i];
    } else if (a == "--model" && i + 1 < argc) {
      model = argv[++i];
    } else if (a == "--served-model-name" && i + 1 < argc) {
      served_name = argv[++i];
    } else if (a == "--host" && i + 1 < argc) {
      host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      port = std::atoi(argv[++i]);
    } else if (a == "--max-model-len" && i + 1 < argc) {
      max_model_len = std::atoll(argv[++i]);
    } else if (a == "--ssl-certfile" && i + 1 < argc) {
      ssl_cert = argv[++i];
    } else if (a == "--ssl-keyfile" && i + 1 < argc) {
      ssl_key = argv[++i];
    } else if (a == "--auth-config" && i + 1 < argc) {
      auth_cfg = argv[++i];
    } else if (a == "--no-tls") {
      ssl_cert.clear();
      ssl_key.clear();
    } else {
      log_msg("unknown argument: " + a);
      return 2;
    }
  }

  if (frontend_bin.empty() || model.empty() || engine_cmd.empty()) {
    log_msg("usage: fpr_launch --frontend BIN --model DIR [--host H] [--port P] [--no-tls] -- <engine_cmd> [args...]");
    return 2;
  }

  std::string ipc_dir = run_dir + "/ipc";
  ::mkdir(run_dir.c_str(), 0755);
  ::mkdir(ipc_dir.c_str(), 0700);
  pid_t self_pid = ::getpid();
  std::string in_path = ipc_dir + "/in_" + std::to_string(self_pid) + ".sock";
  std::string out_path = ipc_dir + "/out_" + std::to_string(self_pid) + ".sock";
  std::string args_path = ipc_dir + "/args_" + std::to_string(self_pid) + ".json";

  int in_fd = make_unix_listener(in_path);
  int out_fd = make_unix_listener(out_path);
  if (in_fd < 0 || out_fd < 0) return 1;

  std::vector<std::string> api_keys;
  if (!auth_cfg.empty()) {
    api_keys = parse_auth_yaml(auth_cfg);
    log_msg("loaded " + std::to_string(api_keys.size()) + " API key(s) from AUTH_CONFIG");
  }

  std::string args_json = build_args_json(model, served_name, max_model_len, spec_k, api_keys,
                                          ssl_cert, ssl_key, responses_store);
  {
    int afd = ::open(args_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (afd < 0) {
      log_msg("failed to create args json: " + std::string(std::strerror(errno)));
      return 1;
    }
    ssize_t w = ::write(afd, args_json.data(), args_json.size());
    ::close(afd);
    if (w != static_cast<ssize_t>(args_json.size())) {
      log_msg("short write to args json");
      return 1;
    }
  }

  struct sigaction sa{};
  sa.sa_handler = on_sig;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
  ::signal(SIGPIPE, SIG_IGN);

  // 1. Spawn frontend_cxx (pure C++ HTTP/TLS/Auth/Tokenizer/SSE server)
  pid_t fe_pid = ::fork();
  if (fe_pid == 0) {
    std::vector<std::string> fa = {
        frontend_bin, "frontend",
        "--host", host,
        "--port", std::to_string(port),
        "--input-listener-fd", std::to_string(in_fd),
        "--output-listener-fd", std::to_string(out_fd),
        "--engine-start-index", "0",
        "--engine-count", "1",
        "--data-parallel-size", "1",
        "--args-json-file", args_path,
    };
    if (!ssl_cert.empty()) { fa.push_back("--ssl-certfile"); fa.push_back(ssl_cert); }
    if (!ssl_key.empty()) { fa.push_back("--ssl-keyfile"); fa.push_back(ssl_key); }
    std::vector<char*> av;
    av.reserve(fa.size() + 1);
    for (auto& s : fa) av.push_back(s.data());
    av.push_back(nullptr);
    ::execv(frontend_bin.c_str(), av.data());
    std::fprintf(stderr, "[fpr_launch] execv(%s) failed: %s\n", frontend_bin.c_str(), std::strerror(errno));
    ::_exit(127);
  }
  ::close(in_fd);
  ::close(out_fd);
  if (fe_pid < 0) {
    log_msg("fork(frontend_cxx) failed");
    return 1;
  }
  log_msg("spawned frontend_cxx pid=" + std::to_string(fe_pid) + " on " + host + ":" + std::to_string(port) +
          (ssl_cert.empty() ? " (HTTP)" : " (HTTPS)"));

  // 2. Spawn Engine Core directly (NO vllm serve!)
  pid_t eng_pid = ::fork();
  if (eng_pid == 0) {
    std::string ep_in = "ipc://" + in_path;
    std::string ep_out = "ipc://" + out_path;
    ::setenv("FPR_IPC_IN", ep_in.c_str(), 1);
    ::setenv("FPR_IPC_OUT", ep_out.c_str(), 1);
    ::setenv("FPR_MODEL", model.c_str(), 1);
    ::setenv("FPR_MAX_MODEL_LEN", std::to_string(max_model_len).c_str(), 1);
    std::vector<char*> av;
    av.reserve(engine_cmd.size() + 1);
    for (auto& s : engine_cmd) av.push_back(s.data());
    av.push_back(nullptr);
    ::execvp(av[0], av.data());
    std::fprintf(stderr, "[fpr_launch] execvp(%s) failed: %s\n", av[0], std::strerror(errno));
    ::_exit(127);
  }
  if (eng_pid < 0) {
    log_msg("fork(engine) failed");
    ::kill(fe_pid, SIGTERM);
    return 1;
  }
  log_msg("spawned engine pid=" + std::to_string(eng_pid) + " (ipc://" + in_path + ")");

  // 3. Supervise both processes cleanly
  int exit_code = 0;
  bool fe_alive = true, eng_alive = true;
  while (fe_alive && eng_alive) {
    if (int s = g_sig.load()) {
      log_msg("received signal " + std::to_string(s) + ": stopping frontend and engine");
      ::kill(fe_pid, SIGTERM);
      ::kill(eng_pid, SIGTERM);
      break;
    }
    int status = 0;
    pid_t w = ::waitpid(-1, &status, WNOHANG);
    if (w > 0) {
      int rc = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1);
      if (w == fe_pid) {
        fe_alive = false;
        log_msg("frontend_cxx exited (rc=" + std::to_string(rc) + "); stopping engine");
        ::kill(eng_pid, SIGTERM);
        exit_code = rc;
      } else if (w == eng_pid) {
        eng_alive = false;
        log_msg("engine exited (rc=" + std::to_string(rc) + "); stopping frontend_cxx");
        ::kill(fe_pid, SIGTERM);
        exit_code = rc;
      }
      break;
    }
    ::usleep(100000);
  }

  // Wait up to 10 s for remaining child, then SIGKILL
  for (int i = 0; i < 100 && (fe_alive || eng_alive); ++i) {
    int status = 0;
    pid_t w = ::waitpid(-1, &status, WNOHANG);
    if (w == fe_pid) fe_alive = false;
    else if (w == eng_pid) eng_alive = false;
    else if (w < 0 && errno == ECHILD) break;
    else ::usleep(100000);
  }
  if (fe_alive) ::kill(fe_pid, SIGKILL);
  if (eng_alive) ::kill(eng_pid, SIGKILL);
  while (::waitpid(-1, nullptr, 0) > 0) {}

  ::unlink(args_path.c_str());
  ::unlink(in_path.c_str());
  ::unlink(out_path.c_str());
  return exit_code;
}
