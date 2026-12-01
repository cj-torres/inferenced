#define _POSIX_C_SOURCE 200809L
#include "system_inference.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
typedef struct { si_model*m; int rc; si_error e; si_result*r; } work;
static void* embed(void*value){work*w=value;const char*texts[]={"Unicode café 日本語"};size_t lengths[]={strlen(texts[0])};w->rc=si_embed_utf8(w->m,"query",texts,lengths,1,2000,&w->r,&w->e);return NULL;}
int main(int argc,char**argv){
    if(argc!=4)return 2;si_client*c=NULL;si_model*m=NULL;si_result*r=NULL;si_error e={0};int rc;
    rc=si_connect(argv[1],2000,&c,&e);if(rc<0)goto done;
    rc=si_acquire(c,"sha256:test","auto","interactive",2000,&m,&e);if(rc<0)goto done;
    if(!strcmp(argv[2],"cancel")){work w={.m=m};pthread_t t;pthread_create(&t,NULL,embed,&w);struct timespec pause={0,100000000};nanosleep(&pause,NULL);si_error cancel_error={0};si_cancel(c,1000,&cancel_error);pthread_join(t,NULL);rc=w.rc;e=w.e;r=w.r;}
    else if(!strcmp(argv[2],"invalid_utf8")){const char*texts[]={"\xc0\x80"};size_t lengths[]={2};rc=si_embed_utf8(m,"query",texts,lengths,1,1000,&r,&e);}
    else {work w={.m=m};embed(&w);rc=w.rc;e=w.e;r=w.r;}
    if(rc==0){if(!r||r->rows!=1||r->dimension!=2||r->vectors[0]!=1.0f||r->vectors[1]!=0.0f){rc=-1;strcpy(e.code,"BAD_RESULT");}else{rc=si_renew(m,1000,&e);if(rc==0)rc=si_release(m,1000,&e);}}
done:printf("%s\n",rc==0?"OK":e.code);si_result_free(r);si_model_free(m);si_disconnect(c);return strcmp(rc==0?"OK":e.code,argv[3])?1:0;
}
