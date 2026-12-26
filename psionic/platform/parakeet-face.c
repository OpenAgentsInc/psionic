/* Process/file/memory/Metal/CUDA effects for the resident Coax Parakeet engine.
 * Model admission, WAV/audio rules, token rendering and JSON are Coax. */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include "parakeet-runtime.h"
#include "psionic-parakeet.h"
#include "parakeet-threads.h"
#include "parakeet-pq8.h"
#ifdef PSIONIC_PARAKEET_CPU_ONLY
#include "parakeet-pq8.c"
#endif
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef PSIONIC_PARAKEET_METAL
#include "parakeet-metal.h"
#define PK_GPU_DEVICE 1 /* backend.coax PK_DEVICE_METAL */
#elif defined(PSIONIC_PARAKEET_CUDA)
#include "parakeet-cuda.h"
#define PK_GPU_DEVICE 2 /* backend.coax PK_DEVICE_CUDA */
#define PK_GPU_DECODER 1 /* device-tdt.coax runs the TDT decoder on the device */
#endif
#ifndef PK_GPU_DECODER
#define PK_GPU_DECODER 0
#endif
#define TOKENS 2560
#define TEXT 8193
#define JSON_MAX 131072
#define NODES 65536
#define VOCAB 8192
#define BYTES 262144
#define MAX_SAMPLES 327520
struct psionic_parakeet {
 float *ew,*dw,*w32,*features,*encoded,*last_features,*last_encoded;double *wave,*w64;int64_t ne,nd,n32,n64;
 coax_string *pieces;uint8_t *bytes;
 int64_t tokens[TOKENS],frames[TOKENS],draft_tokens[TOKENS],draft_frames[TOKENS],stats[4];
 char text[TEXT];int gpu,has_result;psionic_parakeet_info info;
 /* Vocabulary rescoring (GitHub #12670): the admitted terms, the last
  * call's text before rescoring, its rescored tokens and its counts. */
 coax_t_PkvList *vocab;char raw[TEXT];int64_t raw_n,rinfo[6],rtokens[TOKENS],rframes[TOKENS];
 pk_pq8_engine *pq8;int is_pq8;int64_t feat_mels,enc_dim;
};
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static psionic_parakeet *resident;
typedef struct {uint8_t *data;int64_t size;} mapped;
static double now_ms(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000.0+t.tv_nsec/1e6;}
static void error(char *out,size_t cap,const char *message){if(out&&cap)snprintf(out,cap,"%s",message);}
static void status_error(char *out,size_t cap,const char *phase,int status){if(out&&cap)snprintf(out,cap,"Parakeet %s refused (status %d)",phase,status);}
static mapped map_file(const char *path){mapped m={0};int fd=open(path,O_RDONLY);if(fd<0)return m;struct stat st;if(fstat(fd,&st)||st.st_size<=0||(uint64_t)st.st_size>SIZE_MAX){close(fd);return m;}void *p=mmap(NULL,(size_t)st.st_size,PROT_READ,MAP_PRIVATE,fd,0);close(fd);if(p==MAP_FAILED)return m;m.data=p;m.size=st.st_size;return m;}
static void unmap(mapped m){if(m.data)munmap(m.data,(size_t)m.size);}
/* The model's pinned pieces (model-chunks.coax), checked on up to 16 threads:
 * share i of n checks pieces i, i+n, ... and pkrt_open admits the file only
 * when every share answers yes. A thread that cannot start runs inline. */
typedef struct {coax_v_u8 file;int64_t first,step;_Bool ok;} piece_share;
static void *piece_run(void *p){piece_share *s=p;s->ok=pkch_verify(s->file,s->first,s->step);return NULL;}
static int64_t verify_pieces(mapped m,_Bool *answers){
 long cores=8;
#ifdef _SC_NPROCESSORS_ONLN
 cores=sysconf(_SC_NPROCESSORS_ONLN);
#endif
 int64_t n=cores<1?1:cores>16?16:(int64_t)cores;piece_share s[16];pthread_t t[16];int started[16];
 for(int64_t i=0;i<n;i++){s[i]=(piece_share){(coax_v_u8){m.data,m.size},i,n,0};started[i]=pthread_create(&t[i],NULL,piece_run,&s[i])==0;}
 for(int64_t i=0;i<n;i++){if(started[i])pthread_join(t[i],NULL);else piece_run(&s[i]);answers[i]=s[i].ok;}
 return n;
}
static void wipe(void *p,size_t n){if(!p||!n)return;
#ifdef __APPLE__
 (void)memset_s(p,n,0,n);
#else
 /* memset at memory speed; the empty asm that may read *p keeps the stores
  * (explicit_bzero's method). The byte-at-a-time volatile loop this replaces
  * took 70-350 ms per call for the 145 MB work arena (GitHub #12665). */
 memset(p,0,n);__asm__ __volatile__("" : : "r"(p) : "memory");
#endif
}
static void clear_work_locked(psionic_parakeet *s){
 int64_t fm=s->feat_mels?s->feat_mels:128,ed=s->enc_dim?s->enc_dim:1024;
 wipe(s->w32,(size_t)s->n32*sizeof *s->w32);wipe(s->w64,(size_t)s->n64*sizeof *s->w64);if(s->wave)wipe(s->wave,MAX_SAMPLES*sizeof *s->wave);
 wipe(s->features,(size_t)(fm*2048)*sizeof *s->features);wipe(s->encoded,(size_t)(256*ed)*sizeof *s->encoded);
 wipe(s->last_features,(size_t)(fm*2048)*sizeof *s->last_features);wipe(s->last_encoded,(size_t)(256*ed)*sizeof *s->last_encoded);
 wipe(s->tokens,sizeof s->tokens);wipe(s->frames,sizeof s->frames);wipe(s->draft_tokens,sizeof s->draft_tokens);wipe(s->draft_frames,sizeof s->draft_frames);
 wipe(s->stats,sizeof s->stats);wipe(s->text,sizeof s->text);wipe(&s->info,sizeof s->info);s->has_result=0;
 wipe(s->raw,sizeof s->raw);s->raw_n=0;wipe(s->rinfo,sizeof s->rinfo);wipe(s->rtokens,sizeof s->rtokens);wipe(s->rframes,sizeof s->rframes);
 if(s->is_pq8){pk_pq8_clear(s->pq8);return;}
#ifdef PSIONIC_PARAKEET_METAL
 if(s->gpu)pk_metal_clear_work();
#elif defined(PSIONIC_PARAKEET_CUDA)
 if(s->gpu)pk_cuda_clear_work();
#endif
}
static void release(psionic_parakeet *s){if(!s)return;if(s->pq8)pk_pq8_close(s->pq8);free(s->vocab);free(s->ew);free(s->dw);free(s->w32);free(s->w64);free(s->wave);free(s->features);free(s->encoded);free(s->last_features);free(s->last_encoded);free(s->pieces);free(s->bytes);free(s);}
int64_t cxpk_encode(coax_v_f32 ew,coax_v_f32 x,int64_t frames,coax_v_f32 work,coax_v_f32 out){
#ifdef PSIONIC_PARAKEET_METAL
 return pk_metal_encode(ew.data,ew.count,x.data,x.count,frames,work.data,work.count,out.data,out.count);
#elif defined(PSIONIC_PARAKEET_CUDA)
 return pk_cuda_encode(ew.data,ew.count,x.data,x.count,frames,work.data,work.count,out.data,out.count);
#else
 (void)ew;(void)x;(void)frames;(void)work;(void)out;return -1;
#endif
}
int64_t cxpk_decode(coax_v_f32 dw,coax_v_f32 enc,int64_t frames,coax_v_f32 work,coax_v_s64 tokens,coax_v_s64 at,coax_v_s64 result){
#if PK_GPU_DECODER
 return pk_cuda_decode(dw.data,dw.count,enc.data,enc.count,frames,work.data,work.count,tokens.data,tokens.count,at.data,at.count,result.data,result.count);
#else
 (void)dw;(void)enc;(void)frames;(void)work;(void)tokens;(void)at;(void)result;return -1;
#endif
}
#if !defined(PSIONIC_PARAKEET_CUDA)
_Bool pkq_read(coax_v_f32 v){(void)v;return 0;}
#endif
#if !defined(PSIONIC_PARAKEET_METAL) && !defined(PSIONIC_PARAKEET_CUDA)
_Bool pkq_launch(int64_t kind,int64_t items,int64_t n0,int64_t n1,int64_t n2,int64_t n3,int64_t n4,int64_t n5,int64_t n6,int64_t n7,float scale,coax_v_f32 a,coax_v_f32 b,coax_v_f32 c,coax_v_f32 d,coax_v_f32 e,coax_v_f32 f){(void)kind;(void)items;(void)n0;(void)n1;(void)n2;(void)n3;(void)n4;(void)n5;(void)n6;(void)n7;(void)scale;(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;return 0;}
#endif
psionic_parakeet *psionic_parakeet_open(const char *dir,int gpu,char *err,size_t errcap){
 pthread_mutex_lock(&lock);psionic_parakeet *s=NULL; mapped model={0},json={0};coax_t_JvNode *nodes=NULL;int64_t offsets[723];char path[4096];int gpu_effects=0;
 if(resident){error(err,errcap,"one Parakeet model is already open");goto fail;}
 if(!dir||snprintf(path,sizeof path,"%s/model.safetensors",dir)>=(int)sizeof path){error(err,errcap,"invalid model directory");goto fail;}
 if(gpu){
#ifdef PSIONIC_PARAKEET_METAL
 if(!pk_metal_available()){error(err,errcap,"Apple Metal is unavailable");goto fail;}gpu_effects=1;
#elif defined(PSIONIC_PARAKEET_CUDA)
 if(!pk_cuda_available()){char why[600];snprintf(why,sizeof why,"NVIDIA CUDA is unavailable: %s",pk_cuda_error());error(err,errcap,why);goto fail;}gpu_effects=1;
#else
 error(err,errcap,"this build has no GPU backend");goto fail;
#endif
 }
 model=map_file(path);if(!model.data){error(err,errcap,"cannot map model.safetensors");goto fail;}
 if(snprintf(path,sizeof path,"%s/tokenizer.json",dir)>=(int)sizeof path){error(err,errcap,"invalid tokenizer path");goto fail;}
 json=map_file(path);if(!json.data){error(err,errcap,"cannot map tokenizer.json");goto fail;}
 s=calloc(1,sizeof *s);nodes=calloc(NODES,sizeof *nodes);if(!s||!nodes){error(err,errcap,"out of memory");goto fail;}
 s->pieces=calloc(VOCAB,sizeof *s->pieces);s->bytes=calloc(BYTES,1);if(!s->pieces||!s->bytes){error(err,errcap,"out of memory");goto fail;}
 _Bool answers[16];int64_t shares=verify_pieces(model,answers);
 coax_t_PkRtStatus st=pkrt_open((coax_v_u8){model.data,model.size},(coax_v_u8){json.data,json.size},(coax_v_t_JvNode){nodes,NODES},(coax_v_u8){s->bytes,BYTES},(coax_v_string){s->pieces,VOCAB},(coax_v_s64){offsets,723},(coax_v_bool){answers,shares});
 if(st!=COAX_PkRtStatus_ok){status_error(err,errcap,"model",st);goto fail;}
 s->ne=pkrt_encoder_count();s->nd=pkrt_decoder_count();s->ew=calloc((size_t)s->ne,4);s->dw=calloc((size_t)s->nd,4);
 s->n32=pkrt_work32(MAX_SAMPLES);s->n64=pkrt_work64(MAX_SAMPLES);s->w32=calloc((size_t)s->n32,4);s->w64=calloc((size_t)s->n64,8);s->wave=calloc(MAX_SAMPLES,8);s->features=calloc(128*2048,4);s->encoded=calloc(256*1024,4);s->last_features=calloc(128*2048,4);s->last_encoded=calloc(256*1024,4);
 if(!s->ew||!s->dw||!s->w32||!s->w64||!s->wave||!s->features||!s->encoded||!s->last_features||!s->last_encoded){error(err,errcap,"out of memory");goto fail;}
 for(int64_t i=0;i<723;i++){int64_t part=pkrt_part(i);if(part<0)continue;int64_t at=pkrt_at(i),count=pkrt_count(i);memcpy((part?s->dw:s->ew)+at,model.data+offsets[i],(size_t)count*4);}
 #ifdef PSIONIC_PARAKEET_CUDA
 if(gpu&&!pk_cuda_preload(s->ew,s->ne,s->dw,s->nd)){char why[600];snprintf(why,sizeof why,"NVIDIA CUDA could not take the weights: %s",pk_cuda_error());error(err,errcap,why);goto fail;}
 #endif
 pk_threads_start(0);s->gpu=!!gpu;s->feat_mels=128;s->enc_dim=1024;resident=s;unmap(model);unmap(json);free(nodes);pthread_mutex_unlock(&lock);return s;
fail:unmap(model);unmap(json);free(nodes);release(s);
#ifdef PSIONIC_PARAKEET_METAL
 if(gpu_effects)pk_metal_close();
#elif defined(PSIONIC_PARAKEET_CUDA)
 if(gpu_effects)pk_cuda_close();
#else
 (void)gpu_effects;
#endif
 pthread_mutex_unlock(&lock);return NULL;
}
static int device_of(int gpu){
#ifdef PK_GPU_DEVICE
 return gpu?PK_GPU_DEVICE:0;
#else
 return gpu?-1:0;
#endif
}
int psionic_parakeet_device(psionic_parakeet *s){pthread_mutex_lock(&lock);int d=-1;if(s&&s==resident)d=s->is_pq8?pk_pq8_device(s->pq8):device_of(s->gpu);pthread_mutex_unlock(&lock);return d;}
static int valid(psionic_parakeet *s,char *err,size_t cap){if(!s||s!=resident){error(err,cap,"invalid or closed Parakeet handle");return 0;}return 1;}
static void commit(psionic_parakeet *s,const char *draft,const int64_t *stats,int64_t samples,double elapsed,int gpu_used){
 int64_t fm=s->feat_mels?s->feat_mels:128,ed=s->enc_dim?s->enc_dim:1024;
 memcpy(s->text,draft,(size_t)stats[0]+1);memcpy(s->stats,stats,sizeof s->stats);memcpy(s->tokens,s->draft_tokens,(size_t)stats[1]*8);memcpy(s->frames,s->draft_frames,(size_t)stats[1]*8);s->has_result=1;
 if(samples>0){memcpy(s->last_features,s->features,(size_t)(stats[2]*fm)*4);memcpy(s->last_encoded,s->encoded,(size_t)(stats[3]*ed)*4);}
 s->info=(psionic_parakeet_info){samples,stats[2],stats[3],stats[1],stats[0],gpu_used,elapsed};
}
/* With a vocabulary, rescore the decoded tokens (rescore.coax) on the device
 * the decoder used. The recognized text is kept as the raw text; any
 * refusal or device failure leaves the recognized text as the result. */
static void rescore(psionic_parakeet *s,char *draft,int64_t *stats,int64_t cap){
 memcpy(s->raw,draft,(size_t)stats[0]+1);s->raw_n=stats[0];wipe(s->rinfo,sizeof s->rinfo);
 if(!s->vocab||s->vocab->count<1||stats[1]<1)return;
 if(s->is_pq8){
  char text[TEXT];int64_t tb=0,tc=0;
  if(pk_pq8_rescore(s->pq8,s->encoded,stats[3],s->vocab,s->draft_tokens,s->draft_frames,stats[1],s->rtokens,s->rframes,TOKENS,text,(size_t)cap,&tb,&tc,s->rinfo)){
   memcpy(draft,text,(size_t)tb+1);stats[0]=tb;stats[1]=tc;
   memcpy(s->draft_tokens,s->rtokens,(size_t)tc*8);memcpy(s->draft_frames,s->rframes,(size_t)tc*8);
  }
  return;
 }
 int gpu=s->gpu&&PK_GPU_DECODER;int64_t frames=stats[3],need=pkrt_rescore_work(frames);char text[TEXT];int64_t rs[2]={0};
 if(need<1||need>s->n32){s->rinfo[5]=1;return;}
#if PK_GPU_DECODER
 if(gpu&&pk_cuda_bind_decoder(s->dw,s->nd,s->encoded,frames*1024,s->w32,need)!=1){s->rinfo[5]=2;return;}
#endif
 coax_t_PkRtStatus st=pkrt_rescore((coax_v_f32){s->dw,s->nd},(coax_v_string){s->pieces,VOCAB},(coax_v_f32){s->encoded,frames*1024},frames,(coax_v_f32){s->w32,need},gpu,(coax_v_t_PkvList){s->vocab,1},
  (coax_v_s64){s->draft_tokens,stats[1]},(coax_v_s64){s->draft_frames,stats[1]},(coax_v_s64){s->rtokens,TOKENS},(coax_v_s64){s->rframes,TOKENS},(coax_v_u8){(uint8_t*)text,cap},(coax_v_s64){rs,2},(coax_v_s64){s->rinfo,5});
#if PK_GPU_DECODER
 if(gpu&&pk_cuda_unbind()!=1)st=COAX_PkRtStatus_gpu;
#endif
 if(st!=COAX_PkRtStatus_ok){s->rinfo[5]=3;return;}
 memcpy(draft,text,(size_t)rs[0]+1);stats[0]=rs[0];stats[1]=rs[1];
 memcpy(s->draft_tokens,s->rtokens,(size_t)rs[1]*8);memcpy(s->draft_frames,s->rframes,(size_t)rs[1]*8);
}
int psionic_parakeet_vocabulary(psionic_parakeet *s,const char *tsv,size_t n,char *err,size_t errcap){
 pthread_mutex_lock(&lock);int r=-1;
 if(!valid(s,err,errcap))goto done;
 if(n==0){free(s->vocab);s->vocab=NULL;r=0;goto done;}
 if(!tsv||n>65536){error(err,errcap,"the vocabulary is larger than 65536 bytes");goto done;}
 if(!s->vocab&&!(s->vocab=calloc(1,sizeof *s->vocab))){error(err,errcap,"out of memory");goto done;}
 int64_t res[3]={0};coax_v_string pv=s->is_pq8?pk_pq8_pieces(s->pq8):(coax_v_string){s->pieces,VOCAB};
 int64_t st=s->is_pq8?pkv_load_c((coax_rv_u8){(const uint8_t*)tsv,(int64_t)n},pv,(coax_v_t_PkvList){s->vocab,1},(coax_v_s64){res,3}):pkrt_vocab_load((coax_v_u8){(uint8_t*)tsv,(int64_t)n},pv,(coax_v_t_PkvList){s->vocab,1},(coax_v_s64){res,3});
 if(st!=0){static const char *why[6]={"","is too large","has a malformed line","has a malformed term","has a malformed sounds_like list","has a term the model cannot spell"};
  if(err&&errcap)snprintf(err,errcap,"the vocabulary %s (line %lld)",st>0&&st<6?why[st]:"is refused",(long long)res[0]);free(s->vocab);s->vocab=NULL;goto done;}
 r=(int)res[1];
done:pthread_mutex_unlock(&lock);return r;
}
int psionic_parakeet_vocabulary_workspace(psionic_parakeet *s,const char *tsv,size_t n,int *dropped_out,char *err,size_t errcap){
 pthread_mutex_lock(&lock);int r=-1;
 if(dropped_out)*dropped_out=0;
 if(!valid(s,err,errcap))goto done;
 if(n==0){free(s->vocab);s->vocab=NULL;r=0;goto done;}
 if(!tsv||n>65536){error(err,errcap,"the vocabulary is larger than 65536 bytes");goto done;}
 if(!s->vocab&&!(s->vocab=calloc(1,sizeof *s->vocab))){error(err,errcap,"out of memory");goto done;}
 int64_t res[3]={0};coax_v_string pv=s->is_pq8?pk_pq8_pieces(s->pq8):(coax_v_string){s->pieces,VOCAB};
 int64_t st=pkv_load_workspace((coax_rv_u8){(const uint8_t*)tsv,(int64_t)n},pv,(coax_v_t_PkvList){s->vocab,1},(coax_v_s64){res,3});
 if(st!=0){error(err,errcap,"workspace vocabulary refused");free(s->vocab);s->vocab=NULL;goto done;}
 if(dropped_out)*dropped_out=(int)res[2];
 r=(int)res[1];
done:pthread_mutex_unlock(&lock);return r;
}
psionic_parakeet *psionic_parakeet_open_pq8(const char *pq8_path,int preferred_backend,char *err,size_t errcap){
 pthread_mutex_lock(&lock);psionic_parakeet *s=NULL;
 if(resident){error(err,errcap,"one Parakeet model is already open");goto fail;}
 s=calloc(1,sizeof *s);if(!s){error(err,errcap,"out of memory");goto fail;}
 s->pq8=pk_pq8_open(pq8_path,preferred_backend,err,errcap);if(!s->pq8)goto fail;
 coax_t_Pq8Arch a=pk_pq8_arch(s->pq8);s->is_pq8=1;s->feat_mels=a.mels;s->enc_dim=a.enc_dim;s->gpu=(pk_pq8_device(s->pq8)==1);
 s->features=calloc((size_t)(a.mels*2048),4);s->encoded=calloc((size_t)(256*a.enc_dim),4);
 s->last_features=calloc((size_t)(a.mels*2048),4);s->last_encoded=calloc((size_t)(256*a.enc_dim),4);
 if(!s->features||!s->encoded||!s->last_features||!s->last_encoded){error(err,errcap,"out of memory");goto fail;}
 resident=s;pthread_mutex_unlock(&lock);return s;
fail:release(s);pthread_mutex_unlock(&lock);return NULL;
}
int psionic_parakeet_notify_background_drain(psionic_parakeet *s,double max_wait_ms){
 pthread_mutex_lock(&lock);int ok=0;
 if(s&&s==resident){if(s->is_pq8){ok=pk_pq8_drain_background(s->pq8,max_wait_ms);s->gpu=(pk_pq8_device(s->pq8)==1);}else ok=1;}
 pthread_mutex_unlock(&lock);return ok;
}
int psionic_parakeet_notify_foreground_resume(psionic_parakeet *s){
 pthread_mutex_lock(&lock);int ok=0;
 if(s&&s==resident){if(s->is_pq8){ok=pk_pq8_resume_foreground(s->pq8);s->gpu=(pk_pq8_device(s->pq8)==1);}else ok=1;}
 pthread_mutex_unlock(&lock);return ok;
}
int64_t psionic_parakeet_bg_drain_count(psionic_parakeet *s){
 pthread_mutex_lock(&lock);int64_t c=(s&&s==resident&&s->is_pq8)?pk_pq8_bg_drain_count(s->pq8):-1;pthread_mutex_unlock(&lock);return c;
}
int64_t psionic_parakeet_clean_mmap_bytes(psionic_parakeet *s){
 pthread_mutex_lock(&lock);int64_t b=(s&&s==resident&&s->is_pq8)?pk_pq8_clean_mmap_bytes(s->pq8):0;pthread_mutex_unlock(&lock);return b;
}
int64_t psionic_parakeet_dirty_arena_bytes(psionic_parakeet *s){
 pthread_mutex_lock(&lock);int64_t b=(s&&s==resident&&s->is_pq8)?pk_pq8_dirty_arena_bytes(s->pq8):0;pthread_mutex_unlock(&lock);return b;
}
int psionic_parakeet_raw_text(psionic_parakeet *s,char *out,size_t cap){pthread_mutex_lock(&lock);int ok=s&&s==resident&&s->has_result&&out&&cap>(size_t)s->raw_n;if(ok)memcpy(out,s->raw,(size_t)s->raw_n+1);pthread_mutex_unlock(&lock);return ok;}
int psionic_parakeet_vocabulary_info(psionic_parakeet *s,int64_t info[6]){pthread_mutex_lock(&lock);int ok=s&&s==resident&&s->has_result&&info;if(ok)memcpy(info,s->rinfo,sizeof s->rinfo);pthread_mutex_unlock(&lock);return ok;}
int psionic_parakeet_text(psionic_parakeet *s,const float *samples,int64_t n,char *out,size_t cap,char *err,size_t errcap){
 pthread_mutex_lock(&lock);int ok=0;char draft[TEXT];int64_t stats[4]={0};double start=now_ms();
 if(!valid(s,err,errcap))goto done;if(!samples||!out||cap<1||cap>INT64_MAX||!pkrt_audio_count(n)){error(err,errcap,"audio must contain320..327520 mono16kHz samples");goto done;}
 if(s->is_pq8){
  int gpu_used=0;size_t lim=cap<TEXT?cap:TEXT;
  if(!pk_pq8_transcribe(s->pq8,samples,n,s->features,&stats[2],s->encoded,&stats[3],s->draft_tokens,s->draft_frames,TOKENS,draft,lim,&stats[0],&stats[1],&gpu_used,err,errcap))goto done;
  rescore(s,draft,stats,(int64_t)lim);
  commit(s,draft,stats,n,now_ms()-start,gpu_used);memcpy(out,draft,(size_t)stats[0]+1);ok=1;goto done;
 }
 coax_t_PkRtStatus st=pkrt_transcribe((coax_v_f32){s->ew,s->ne},(coax_v_f32){s->dw,s->nd},(coax_v_string){s->pieces,VOCAB},(coax_v_f32){(float*)samples,n},s->gpu,s->gpu&&PK_GPU_DECODER,(coax_v_f64){s->wave,MAX_SAMPLES},(coax_v_f64){s->w64,s->n64},(coax_v_f32){s->w32,s->n32},(coax_v_f32){s->features,128*2048},(coax_v_f32){s->encoded,256*1024},(coax_v_s64){s->draft_tokens,TOKENS},(coax_v_s64){s->draft_frames,TOKENS},(coax_v_u8){(uint8_t*)draft,cap<TEXT?(int64_t)cap:TEXT},(coax_v_s64){stats,4});
 if(st!=COAX_PkRtStatus_ok){status_error(err,errcap,"transcription",st);goto done;}
 rescore(s,draft,stats,cap<TEXT?(int64_t)cap:TEXT);
 commit(s,draft,stats,n,now_ms()-start,s->gpu);memcpy(out,draft,(size_t)stats[0]+1);ok=1;
done:pthread_mutex_unlock(&lock);return ok;
}
int psionic_parakeet_text_features(psionic_parakeet *s,const float *features,int64_t feat_frames,char *out,size_t cap,char *err,size_t errcap){
 pthread_mutex_lock(&lock);int ok=0;char draft[TEXT];int64_t stats[4]={0};double start=now_ms();
 if(!valid(s,err,errcap))goto done;if(!s->is_pq8||!features||!out||feat_frames<1||feat_frames>2048||cap<1||cap>INT64_MAX){error(err,errcap,"features require an open .pq8 engine and 1..2048 frames");goto done;}
 int gpu_used=0;size_t lim=cap<TEXT?cap:TEXT;stats[2]=feat_frames;
 memcpy(s->features,features,(size_t)(feat_frames*s->feat_mels)*4);
 if(!pk_pq8_transcribe_features(s->pq8,s->features,feat_frames,s->encoded,&stats[3],s->draft_tokens,s->draft_frames,TOKENS,draft,lim,&stats[0],&stats[1],&gpu_used,err,errcap))goto done;
 rescore(s,draft,stats,(int64_t)lim);
 commit(s,draft,stats,feat_frames*160,now_ms()-start,gpu_used);memcpy(out,draft,(size_t)stats[0]+1);ok=1;
done:pthread_mutex_unlock(&lock);return ok;
}
int psionic_parakeet_decode(psionic_parakeet *s,const float *encoded,int64_t frames,char *out,size_t cap,char *err,size_t errcap){
 pthread_mutex_lock(&lock);int ok=0;char draft[TEXT];int64_t stats[4]={0};double start=now_ms();
 if(!valid(s,err,errcap))goto done;if(!encoded||!out||frames<1||frames>256||cap<1||cap>INT64_MAX){error(err,errcap,"encoded frames must be 1..256 rows of1024");goto done;}
 if(s->is_pq8){
  int gpu_used=0;size_t lim=cap<TEXT?cap:TEXT;
  if(!pk_pq8_decode_frames(s->pq8,encoded,frames,s->draft_tokens,s->draft_frames,TOKENS,draft,lim,&stats[0],&stats[1],&gpu_used,err,errcap))goto done;
  stats[3]=frames;memcpy(s->encoded,encoded,(size_t)(frames*s->enc_dim)*4);
  rescore(s,draft,stats,(int64_t)lim);
  commit(s,draft,stats,0,now_ms()-start,gpu_used);memcpy(out,draft,(size_t)stats[0]+1);ok=1;goto done;
 }
 coax_t_PkRtStatus st=pkrt_decode((coax_v_f32){s->dw,s->nd},(coax_v_string){s->pieces,VOCAB},(coax_v_f32){(float*)encoded,frames*1024},frames,(coax_v_f32){s->w32,s->n32},(coax_v_s64){s->draft_tokens,TOKENS},(coax_v_s64){s->draft_frames,TOKENS},(coax_v_u8){(uint8_t*)draft,cap<TEXT?(int64_t)cap:TEXT},(coax_v_s64){stats,4},s->gpu&&PK_GPU_DECODER);
 if(st!=COAX_PkRtStatus_ok){status_error(err,errcap,"decode",st);goto done;}stats[3]=frames;commit(s,draft,stats,0,now_ms()-start,s->gpu&&PK_GPU_DECODER);memcpy(out,draft,(size_t)stats[0]+1);ok=1;
done:pthread_mutex_unlock(&lock);return ok;
}
int psionic_parakeet_last_info(psionic_parakeet *s,psionic_parakeet_info *out){pthread_mutex_lock(&lock);int ok=s&&s==resident&&s->has_result&&out;if(ok)*out=s->info;pthread_mutex_unlock(&lock);return ok;}
int psionic_parakeet_decoder_threads(psionic_parakeet *s){pthread_mutex_lock(&lock);int n=s&&s==resident?(s->is_pq8?pk_pq8_threads(s->pq8):pk_threads_count()):0;pthread_mutex_unlock(&lock);return n;}
int psionic_parakeet_clear(psionic_parakeet *s){pthread_mutex_lock(&lock);int ok=s&&s==resident;if(ok)clear_work_locked(s);pthread_mutex_unlock(&lock);return ok;}
int64_t psionic_parakeet_tokens(psionic_parakeet *s,int64_t *tokens,int64_t *frames,size_t cap){pthread_mutex_lock(&lock);int64_t n=-1;if(s&&s==resident&&s->has_result&&tokens&&frames&&cap>=(size_t)s->stats[1]){n=s->stats[1];memcpy(tokens,s->tokens,(size_t)n*8);memcpy(frames,s->frames,(size_t)n*8);}pthread_mutex_unlock(&lock);return n;}
int psionic_parakeet_json(psionic_parakeet *s,char *out,size_t cap){pthread_mutex_lock(&lock);int ok=0;if(s&&s==resident&&s->has_result&&out&&cap<=INT64_MAX){uint8_t draft[JSON_MAX];int64_t n=pkrt_json((coax_string){s->text,s->stats[0]},device_of(s->info.gpu),s->info.samples,(coax_v_s64){s->stats,4},(coax_v_s64){s->tokens,s->stats[1]},(coax_v_s64){s->frames,s->stats[1]},(coax_v_u8){draft,sizeof draft});if(n>=0&&(size_t)n<cap){memcpy(out,draft,(size_t)n);out[n]=0;ok=1;}}pthread_mutex_unlock(&lock);return ok;}
int64_t psionic_parakeet_stage(psionic_parakeet *s,int stage,float *out,size_t cap){pthread_mutex_lock(&lock);int64_t n=-1;if(s&&s==resident&&s->has_result&&s->info.samples>0&&out&&(stage==0||stage==1)){int64_t fm=s->feat_mels?s->feat_mels:128,ed=s->enc_dim?s->enc_dim:1024;int64_t size=stage==0?s->info.feature_frames*fm:s->info.encoded_frames*ed;if(cap>=(size_t)size){memcpy(out,stage==0?s->last_features:s->last_encoded,(size_t)size*4);n=size;}}pthread_mutex_unlock(&lock);return n;}
void psionic_parakeet_close(psionic_parakeet *s){pthread_mutex_lock(&lock);if(s&&s==resident){clear_work_locked(s);resident=NULL;
 if(!s->is_pq8){
  pk_threads_stop();
#ifdef PSIONIC_PARAKEET_METAL
  pk_metal_close();
#elif defined(PSIONIC_PARAKEET_CUDA)
  if(s->gpu)pk_cuda_close();
#endif
 }
 release(s);}pthread_mutex_unlock(&lock);}
#ifndef PSIONIC_PARAKEET_LIBRARY
static int write_bytes(const char *path,const void *data,size_t bytes){FILE*f=fopen(path,"wb");if(!f)return 0;int ok=fwrite(data,1,bytes,f)==bytes;return fclose(f)==0&&ok;}
static int dump(psionic_parakeet *s,const char *prefix){char path[4096],json[JSON_MAX];if(!psionic_parakeet_json(s,json,sizeof json))return 0;
 snprintf(path,sizeof path,"%s.tokens.json",prefix);if(!write_bytes(path,json,strlen(json)))return 0;
 if(s->info.samples){snprintf(path,sizeof path,"%s.features.f32",prefix);if(!write_bytes(path,s->last_features,(size_t)s->info.feature_frames*128*4))return 0;snprintf(path,sizeof path,"%s.encoded.f32",prefix);if(!write_bytes(path,s->last_encoded,(size_t)s->info.encoded_frames*1024*4))return 0;}return 1;}
int pkfile_main(int argc,char **argv);
int main(int argc,char **argv){return pkfile_main(argc,argv);}
#endif
