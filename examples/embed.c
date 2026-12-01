#include "system_inference.h"
#include <stdio.h>
#include <string.h>
int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: %s PROFILE_ID TEXT [SOCKET]\n",argv[0]);return 2;}
    si_client*c=NULL;si_model*m=NULL;si_result*r=NULL;si_error e={0};int status=1;
    if(si_connect(argc>3?argv[3]:NULL,3000,&c,&e)<0)goto done;
    if(si_acquire(c,argv[1],"auto","interactive",60000,&m,&e)<0)goto done;
    const char*texts[]={argv[2]};size_t lengths[]={strlen(argv[2])};
    if(si_embed_utf8(m,"query",texts,lengths,1,3000,&r,&e)<0)goto done;
    printf("profile=%s rows=%zu dimension=%zu execution=%s\n",r->profile_id,r->rows,r->dimension,r->execution_id);
    if(si_release(m,3000,&e)<0)goto done;status=0;
done:if(status)fprintf(stderr,"%s: %s\n",e.code,e.message);si_result_free(r);si_model_free(m);si_disconnect(c);return status;
}
