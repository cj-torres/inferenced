#include "../c/system_inference.h"
#include <stdio.h>
int main(int argc,char**argv){
 if(argc!=3)return 2;si_client*c=NULL;si_error error={0};si_v2_result*result=NULL;
 int status=si_v2_connect(argv[1],2000,&c,&error);
 if(!status)status=si_v2_wait_result(c,"j_abcdefghijklmnop",argv[2],2000,&result,&error);
 if(!status)printf("OK %d %zu\n",(int)result->task,result->rows);else printf("ERROR %s\n",error.code);
 si_v2_result_free(result);if(c)si_disconnect(c);return status?1:0;
}
