// Firm reason: 5 (thin POSIX realpath/openat(O_NOFOLLOW)/fork/execvp confined git-tracked file reader around Coax q4_ngram_index_span and #authority inkling_rc10f_plan_draft; holds no policy logic)
/* Psionic Inkling RC-10F (psionic#1260): Confined Git-Tracked Workspace AST Token Collector.
   Strictly enumerates git-tracked source files inside realpath(dir_path) via direct execvp("git")
   (zero shell evaluation, zero symlink escape outside dir_path, <= 16 MiB bounded host RAM). */
#ifndef PSIONIC_INKLING_WORKSPACE_H
#define PSIONIC_INKLING_WORKSPACE_H

#include "inkling-engine.h"
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

/* Hard cap: 1,048,576 int32 tokens (4 MiB) + 4 MiB eff_ws + 1.125 MiB hash table < 10 MiB <= 16 MiB. */
#define INK_WS_MAX_TOKENS    (1024 * 1024)
#define INK_WS_MAX_FILE_SIZE (256 * 1024)
#define INK_REQ_WS_MAX_TOKS  65536

static inline int ink_ws_has_source_ext(const char *path) {
    if (!path) return 0;
    const char *dot = strrchr(path, '.');
    if (!dot || !dot[1]) return 0;
    static const char *const exts[] = {
        ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cu", ".cuh",
        ".m", ".mm", ".metal", ".coax", ".rs", ".ts", ".tsx", ".js",
        ".jsx", ".mjs", ".cjs", ".py", ".go", ".swift", ".kt", ".java",
        ".json", ".toml", ".yaml", ".yml", ".md", ".sh", ".sql", NULL
    };
    for (int i = 0; exts[i]; i++) {
        if (strcmp(dot, exts[i]) == 0) return 1;
    }
    return 0;
}

static inline int ink_ws_path_within_root(const char *canon_root, const char *candidate_path,
                                          char *out_canon, size_t out_cap) {
#ifdef _WIN32
    (void)canon_root; (void)candidate_path; (void)out_canon; (void)out_cap;
    return 0;
#else
    if (!canon_root || !canon_root[0] || !candidate_path || !candidate_path[0]) return 0;
    char resolved[PATH_MAX];
    if (!realpath(candidate_path, resolved)) return 0;
    size_t rlen = strlen(canon_root);
    while (rlen > 1 && canon_root[rlen - 1] == '/') rlen--;
    if (strncmp(resolved, canon_root, rlen) != 0) return 0;
    if (resolved[rlen] != '\0' && resolved[rlen] != '/') return 0;
    if (out_canon && out_cap > 0) {
        if (snprintf(out_canon, out_cap, "%s", resolved) >= (int)out_cap) return 0;
    }
    return 1;
#endif
}

static inline int ink_ws_append_confined_file(const InkSession *s, const char *canon_root,
                                              const char *rel_or_abs, int check_ext,
                                              int32_t **io_buf, int *io_len, int *io_cap,
                                              int max_toks) {
#ifdef _WIN32
    (void)s; (void)canon_root; (void)rel_or_abs; (void)check_ext;
    (void)io_buf; (void)io_len; (void)io_cap; (void)max_toks;
    return 0;
#else
    if (!s || !canon_root || !rel_or_abs || !io_buf || !io_len || !io_cap) return 0;
    if (*io_len >= max_toks) return 0;
    if (strstr(rel_or_abs, "..") != NULL) return 0;
    if (check_ext && !ink_ws_has_source_ext(rel_or_abs)) return 0;

    char joined[PATH_MAX];
    if (rel_or_abs[0] == '/') {
        if (snprintf(joined, sizeof joined, "%s", rel_or_abs) >= (int)sizeof joined) return 0;
    } else {
        if (snprintf(joined, sizeof joined, "%s/%s", canon_root, rel_or_abs) >= (int)sizeof joined) return 0;
    }
    char canon_file[PATH_MAX];
    if (!ink_ws_path_within_root(canon_root, joined, canon_file, sizeof canon_file)) return 0;

    struct stat lst;
    if (lstat(canon_file, &lst) != 0 || !S_ISREG(lst.st_mode)) return 0;
#ifdef O_NOFOLLOW
    int fd = open(canon_file, O_RDONLY | O_NOFOLLOW);
#else
    int fd = open(canon_file, O_RDONLY);
#endif
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_dev != lst.st_dev || st.st_ino != lst.st_ino ||
        st.st_size <= 0 || st.st_size > INK_WS_MAX_FILE_SIZE) {
        close(fd);
        return 0;
    }
    size_t fsz = (size_t)st.st_size;
    char *text = (char *)malloc(fsz + 1);
    if (!text) { close(fd); return 0; }
    size_t got = 0;
    while (got < fsz) {
        ssize_t r = read(fd, text + got, fsz - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(fd);
    if (got == 0 || memchr(text, '\0', got) != NULL) {
        free(text);
        return 0;
    }
    text[got] = '\0';

    int rem = max_toks - *io_len - 1;
    if (rem < 4) { free(text); return 0; }
    int tok_room = (int)got + 8;
    if (tok_room > rem) tok_room = rem;
    if (*io_len + tok_room + 1 > *io_cap) {
        int ncap = *io_cap > 0 ? *io_cap * 2 : 16384;
        while (ncap < *io_len + tok_room + 1) ncap *= 2;
        if (ncap > max_toks) ncap = max_toks;
        int32_t *nb = (int32_t *)realloc(*io_buf, (size_t)ncap * sizeof(int32_t));
        if (!nb) { free(text); return 0; }
        *io_buf = nb;
        *io_cap = ncap;
    }
    int avail = *io_cap - *io_len - 1;
    if (avail < 4) { free(text); return 0; }
    int n_enc = ink_encode(s, text, got, *io_buf + *io_len, avail, 0);
    free(text);
    if (n_enc < 4) return 0;
    *io_len += n_enc;
    (*io_buf)[(*io_len)++] = -1; /* exact file/snippet boundary sentinel for q4_ngram */
    return n_enc;
#endif
}

static inline int ink_ws_collect_git_dir_tokens(const InkSession *s, const char *dir_path,
                                                char *out_canon_root, size_t canon_cap,
                                                int32_t **out_toks, int *out_n_toks,
                                                char *err, size_t err_bytes) {
#ifdef _WIN32
    (void)s; (void)dir_path; (void)out_canon_root; (void)canon_cap;
    if (out_toks) *out_toks = NULL;
    if (out_n_toks) *out_n_toks = 0;
    if (err && err_bytes) snprintf(err, err_bytes, "--workspace-index is not supported on Windows");
    return -1;
#else
    if (out_toks) *out_toks = NULL;
    if (out_n_toks) *out_n_toks = 0;
    if (!s || !dir_path || !dir_path[0]) {
        if (err && err_bytes) snprintf(err, err_bytes, "empty workspace-index directory");
        return -1;
    }
    char canon_root[PATH_MAX];
    struct stat st;
    if (!realpath(dir_path, canon_root) || stat(canon_root, &st) != 0 || !S_ISDIR(st.st_mode)) {
        if (err && err_bytes) snprintf(err, err_bytes, "workspace-index directory not found: %s", dir_path);
        return -1;
    }
    if (out_canon_root && canon_cap > 0) {
        size_t clen = strlen(canon_root);
        if (clen >= canon_cap) {
            if (err && err_bytes) snprintf(err, err_bytes, "workspace-index path too long");
            return -1;
        }
        memcpy(out_canon_root, canon_root, clen + 1);
    }

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        if (err && err_bytes) snprintf(err, err_bytes, "pipe failed for git ls-files");
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        if (err && err_bytes) snprintf(err, err_bytes, "fork failed for git ls-files");
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        (void)dup2(pipefd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { (void)dup2(devnull, STDERR_FILENO); close(devnull); }
        close(pipefd[1]);
        char *const argv[] = { "git", "-C", canon_root, "ls-files", "-z", NULL };
        execvp("git", argv);
        _exit(127);
    }
    close(pipefd[1]);

    size_t list_cap = 65536, list_len = 0;
    size_t max_list_bytes = 4u * 1024u * 1024u;
    char *list_buf = (char *)malloc(list_cap);
    if (list_buf) {
        for (;;) {
            if (list_len + 4096 > list_cap) {
                if (list_cap >= max_list_bytes) break;
                size_t nc = list_cap * 2;
                if (nc > max_list_bytes) nc = max_list_bytes;
                char *nb = (char *)realloc(list_buf, nc);
                if (!nb) break;
                list_buf = nb;
                list_cap = nc;
            }
            ssize_t r = read(pipefd[0], list_buf + list_len, list_cap - list_len);
            if (r <= 0) break;
            list_len += (size_t)r;
        }
    }
    close(pipefd[0]);
    int wstatus = 0;
    (void)waitpid(pid, &wstatus, 0);
    if (!list_buf || !WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
        free(list_buf);
        if (err && err_bytes) snprintf(err, err_bytes, "git -C %s ls-files failed (directory must be inside a git repository)", canon_root);
        return -1;
    }

    int32_t *tok_buf = NULL;
    int tok_len = 0, tok_cap = 0;
    size_t pos = 0;
    while (pos < list_len && tok_len < INK_WS_MAX_TOKENS) {
        const char *nul = (const char *)memchr(list_buf + pos, '\0', list_len - pos);
        if (!nul) break;
        const char *rel = list_buf + pos;
        if (rel[0] != '\0' && rel[0] != '/') {
            (void)ink_ws_append_confined_file(s, canon_root, rel, 1, &tok_buf, &tok_len, &tok_cap, INK_WS_MAX_TOKENS);
        }
        pos = (size_t)(nul - list_buf) + 1;
    }
    free(list_buf);
    if (out_toks) *out_toks = tok_buf; else free(tok_buf);
    if (out_n_toks) *out_n_toks = tok_len;
    return tok_len;
#endif
}

#endif /* PSIONIC_INKLING_WORKSPACE_H */
