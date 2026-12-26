/* The protobuf answer for each JSON body in serve-proto-oracle.h, printed as
   hex for serve_proto_oracle.py --check-answers; plus native refusals. */
#include "serve-proto.h"
#include "serve-proto-oracle.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static coax_string str(const char *s){return (coax_string){s,(int64_t)strlen(s)};}

int main(void){
    static uint8_t out[1<<18], arena[1<<22];
    coax_v_u8 o={out,sizeof out}, a={arena,sizeof arena};
    for(size_t i=0;i<sizeof(answer_bodies)/sizeof(*answer_bodies);i++){
        coax_t_SpBody b=sp_answer(str(answer_bodies[i]),o,a);
        assert(b.code==COAX_SvCode_none && b.from==0 && b.to>0);
        const char *head=strstr((const char*)out,"\r\n\r\n");assert(head);
        assert(strstr((const char*)out,"Content-Type: application/x-protobuf\r\n")<head);
        size_t start=(size_t)(head+4-(const char*)out);
        for(size_t k=start;k<(size_t)b.to;k++)printf("%02x",out[k]);
        printf("\n");
    }
    for(size_t i=0;i<sizeof(v1beta1_answer_bodies)/sizeof(*v1beta1_answer_bodies);i++){
        coax_t_SpBody b=sp_v1beta1_answer(str(v1beta1_answer_bodies[i]),o,a);
        assert(b.code==COAX_SvCode_none && b.from==0 && b.to>0);
        const char *head=strstr((const char*)out,"\r\n\r\n");assert(head);
        assert(strstr((const char*)out,"Content-Type: application/x-protobuf\r\n")<head);
        size_t start=(size_t)(head+4-(const char*)out);
        for(size_t k=start;k<(size_t)b.to;k++)printf("%02x",out[k]);
        printf("\n");
    }
    /* Anything that is not a rendered answer body is refused, not guessed at. */
    assert(sp_answer(str("[]"),o,a).code==COAX_SvCode_internal);
    assert(sp_answer(str("{\"model\":\"m\",\"extra\":1}"),o,a).code==COAX_SvCode_internal);
    assert(sp_answer(str(answer_bodies[0]),(coax_v_u8){out,40},a).code==COAX_SvCode_internal);
    assert(sp_answer(str(answer_bodies[0]),o,(coax_v_u8){arena,1000}).code==COAX_SvCode_internal);
    assert(sp_v1beta1_answer(str("[]"),o,a).code==COAX_SvCode_internal);
    assert(sp_v1beta1_answer(str("{\"model\":\"m\",\"answers\":{\"x\":{\"type\":\"locate\",\"spans\":[{\"start\":-1,\"end\":1,\"text\":\"a\",\"score\":0.5}]}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":1}"),o,a).code==COAX_SvCode_internal);
    assert(sp_v1beta1_answer(str(v1beta1_answer_bodies[0]),(coax_v_u8){out,40},a).code==COAX_SvCode_internal);
    assert(sp_v1beta1_answer(str(v1beta1_answer_bodies[0]),o,(coax_v_u8){arena,1000}).code==COAX_SvCode_internal);

    /* Regression 4B: RFC 8259 reordered keys must encode bit-identically to canonical order. */
    static uint8_t out_b[1<<20];
    coax_v_u8 ob={out_b,sizeof out_b};
    const char *c1="{\"model\":\"m\",\"answers\":{\"q\":{\"type\":\"choice\",\"choice\":\"yes\",\"confidence\":0.875,\"probabilities\":{\"yes\":0.875,\"no\":0.125},\"logits\":[1.5,-0.5]}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":7}";
    const char *c2="{\"model\":\"m\",\"answers\":{\"q\":{\"probabilities\":{\"yes\":0.875,\"no\":0.125},\"logits\":[1.5,-0.5],\"confidence\":0.875,\"choice\":\"yes\",\"type\":\"choice\"}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":7}";
    coax_t_SpBody r1=sp_v1beta1_answer(str(c1),o,a);
    coax_t_SpBody r2=sp_v1beta1_answer(str(c2),ob,a);
    assert(r1.code==COAX_SvCode_none && r2.code==COAX_SvCode_none && r1.to==r2.to);
    assert(memcmp(out,out_b,(size_t)r1.to)==0);

    const char *s1="{\"model\":\"m\",\"answers\":{\"s\":{\"type\":\"score\",\"score\":2.5,\"confidence\":0.75,\"selected\":\"high\",\"probabilities\":{\"low\":0.25,\"high\":0.75},\"legend\":{\"low\":\"L\",\"high\":[\"H\",1]},\"raw_logits\":[-1.0,2.0]}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0,\"sequences\":1},\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":3}";
    const char *s2="{\"model\":\"m\",\"answers\":{\"s\":{\"legend\":{\"low\":\"L\",\"high\":[\"H\",1]},\"raw_logits\":[-1.0,2.0],\"probabilities\":{\"low\":0.25,\"high\":0.75},\"confidence\":0.75,\"score\":2.5,\"selected\":\"high\",\"type\":\"score\"}},\"usage\":{\"sequences\":1,\"input_tokens\":10,\"output_tokens\":0},\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":3}";
    r1=sp_v1beta1_answer(str(s1),o,a);
    r2=sp_v1beta1_answer(str(s2),ob,a);
    assert(r1.code==COAX_SvCode_none && r2.code==COAX_SvCode_none && r1.to==r2.to);
    assert(memcmp(out,out_b,(size_t)r1.to)==0);

    const char *n1="{\"model\":\"m\",\"answers\":{\"n\":{\"type\":\"noul\",\"noul\":0.9,\"logits\":[-0.5,1.7]}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":1}";
    const char *n2="{\"model\":\"m\",\"answers\":{\"n\":{\"logits\":[-0.5,1.7],\"noul\":0.9,\"type\":\"noul\"}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":1}";
    r1=sp_v1beta1_answer(str(n1),o,a);
    r2=sp_v1beta1_answer(str(n2),ob,a);
    assert(r1.code==COAX_SvCode_none && r2.code==COAX_SvCode_none && r1.to==r2.to);
    assert(memcmp(out,out_b,(size_t)r1.to)==0);

    const char *a1="{\"model\":\"m\",\"answers\":{\"q\":{\"type\":\"choice\",\"choice\":\"yes\",\"confidence\":0.875,\"probabilities\":{\"yes\":0.875,\"no\":0.125}}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":7}";
    const char *a2="{\"model\":\"m\",\"answers\":{\"q\":{\"probabilities\":{\"yes\":0.875,\"no\":0.125},\"confidence\":0.875,\"choice\":\"yes\",\"type\":\"choice\"}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":7}";
    r1=sp_answer(str(a1),o,a);
    r2=sp_answer(str(a2),ob,a);
    assert(r1.code==COAX_SvCode_none && r2.code==COAX_SvCode_none && r1.to==r2.to);
    assert(memcmp(out,out_b,(size_t)r1.to)==0);

    assert(sp_v1beta1_answer(str("{\"model\":\"m\",\"answers\":{\"q\":{\"type\":\"choice\",\"type\":\"choice\",\"choice\":\"yes\"}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":1}"),o,a).code==COAX_SvCode_internal);
    assert(sp_v1beta1_answer(str("{\"model\":\"m\",\"answers\":{\"q\":{\"choice\":\"yes\"}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":1}"),o,a).code==COAX_SvCode_internal);

    /* Regression 4A: 512 locate spans (>120 KiB > 64 KiB) and 3 x 24 KiB spans encode cleanly. */
    char *big_json=(char*)malloc(524288);
    uint8_t *big_out=(uint8_t*)malloc(1<<20);
    uint8_t *big_arena=(uint8_t*)malloc(8<<20);
    assert(big_json && big_out && big_arena);
    int pos=snprintf(big_json,524288,"{\"model\":\"m\",\"answers\":{\"loc\":{\"spans\":[");
    char span_txt[231];
    memset(span_txt,'x',230);span_txt[230]='\0';
    for(int s=0;s<512;s++){
        pos+=snprintf(big_json+pos,524288-(size_t)pos,"%s{\"start\":%d,\"end\":%d,\"text\":\"%s\",\"score\":0.875}",
                      s?",":"",s*240,s*240+230,span_txt);
    }
    pos+=snprintf(big_json+pos,524288-(size_t)pos,"],\"type\":\"locate\"}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":12}");
    coax_t_SpBody rb512=sp_v1beta1_answer((coax_string){big_json,pos},(coax_v_u8){big_out,1<<20},(coax_v_u8){big_arena,8<<20});
    assert(rb512.code==COAX_SvCode_none && rb512.to>115000);

    char *wide_txt=(char*)malloc(24001);
    assert(wide_txt);
    memset(wide_txt,'w',24000);wide_txt[24000]='\0';
    pos=snprintf(big_json,524288,"{\"model\":\"m\",\"answers\":{\"loc\":{\"type\":\"locate\",\"spans\":[");
    for(int s=0;s<3;s++){
        pos+=snprintf(big_json+pos,524288-(size_t)pos,"%s{\"start\":%d,\"end\":%d,\"text\":\"%s\",\"score\":0.95}",
                      s?",":"",s*25000,s*25000+24000,wide_txt);
    }
    pos+=snprintf(big_json+pos,524288-(size_t)pos,"]}},\"usage\":null,\"service\":{\"door\":\"d\",\"version\":\"v\",\"identity\":\"i\"},\"latency_ms\":5}");
    coax_t_SpBody rb3x24=sp_v1beta1_answer((coax_string){big_json,pos},(coax_v_u8){big_out,1<<20},(coax_v_u8){big_arena,8<<20});
    assert(rb3x24.code==COAX_SvCode_none && rb3x24.to>72000);
    free(wide_txt);free(big_arena);free(big_out);free(big_json);

    fprintf(stderr,"serve protobuf native: %zu+%zu answers encoded, 8 refusals + 4A/4B regressions\n",
            sizeof(answer_bodies)/sizeof(*answer_bodies),
            sizeof(v1beta1_answer_bodies)/sizeof(*v1beta1_answer_bodies));
    return 0;
}
