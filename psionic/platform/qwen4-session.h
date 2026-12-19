/* Qwen4 session sampling & grammar EOS-fallback state hooks (PBD-02 / psionic#1290). */
#ifndef PSIONIC_QWEN4_SESSION_H
#define PSIONIC_QWEN4_SESSION_H

#include "qwen4-engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Consumes and clears any latched all-masked EOS fallback from the most recent
   GPU or host sampling step on `s` (returns 1 if triggered, else 0). */
int qwen4_session_consume_eos_fallback(Qwen4Session *s);

/* Latches an all-masked EOS fallback on `s` when constrained decoding or host
   filtering eliminates 100% of finite unmasked candidates (`> -1.5e38f`). */
void qwen4_session_record_eos_fallback(Qwen4Session *s);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_QWEN4_SESSION_H */
