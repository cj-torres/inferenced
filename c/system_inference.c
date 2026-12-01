#define _GNU_SOURCE
#include "system_inference.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <fcntl.h>
#include <math.h>
#include <locale.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define REQ_MAX (256u * 1024u)
#define RES_MAX (4u * 1024u * 1024u)
#define NODE_MAX 262144u
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24, "IEEE float32 required");
struct si_client { int fd; pthread_mutex_t call, send, state; unsigned long sequence;
    char active[64], instance[257]; int cancelled, version; };
struct si_model { si_client *client; char lease[257], profile[257], bundle[257], execution[257];
    char dtype[17], normalization[17]; size_t dimension; double norm_tolerance; int released, tensor_task; char *description_json; };
typedef struct { char *s; size_t n, cap; } buf;
typedef struct { int type, child, next, integer; char *str; double number; } node;
typedef struct { char *raw; size_t pos, len, used, cap; node *nodes; int bad; } json;
enum { JOBJ=1, JARR, JSTR, JNUM, JTRUE, JFALSE, JNULL };

static int fail(si_error *e, const char *code, const char *msg, int retry) {
    if(e){ memset(e,0,sizeof(*e)); snprintf(e->code,sizeof(e->code),"%s",code);
        snprintf(e->message,sizeof(e->message),"%s",msg); e->retryable=retry; } return -1;
}
static int proto(si_error *e){ return fail(e,"PROTOCOL_ERROR","Invalid inference response",0); }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9; }
static int timeout_valid(uint32_t t,si_error *e){ return t>=1&&t<=60000?0:fail(e,"INVALID_ARGUMENT","Timeout must be 1..60000 milliseconds",0); }
static int lock_until(pthread_mutex_t *m,double deadline){
    int r; struct timespec delay={0,1000000};
    while((r=pthread_mutex_trylock(m))==EBUSY){ if(now()>=deadline)return -1; nanosleep(&delay,NULL); } return r? -1:0;
}
static int utf8(const unsigned char *s,size_t n){
    for(size_t i=0;i<n;){ unsigned c=s[i++], k=0, cp;
        if(c<0x80){ if(c==0)return 0; continue; }
        if(c>=0xc2&&c<=0xdf){ k=1;cp=c&31; }
        else if(c>=0xe0&&c<=0xef){ k=2;cp=c&15; }
        else if(c>=0xf0&&c<=0xf4){ k=3;cp=c&7; }else return 0;
        if(n-i<k)return 0;
        for(unsigned j=0;j<k;j++){ if((s[i]&0xc0)!=0x80)return 0;cp=(cp<<6)|(s[i++]&63); }
        if((k==1&&cp<0x80)||(k==2&&cp<0x800)||(k==3&&cp<0x10000)||cp>0x10ffff||(cp>=0xd800&&cp<=0xdfff))return 0;
    }return 1;
}
static int add(buf *b,const void *s,size_t n){
    if(n>REQ_MAX||b->n>REQ_MAX-n)return -1;
    if(b->n+n+1>b->cap){size_t c=b->cap?b->cap:256;while(c<b->n+n+1)c*=2;char*p=realloc(b->s,c);if(!p)return -1;b->s=p;b->cap=c;}
    memcpy(b->s+b->n,s,n);b->n+=n;b->s[b->n]=0;return 0;
}
static int lit(buf*b,const char*s){return add(b,s,strlen(s));}
static int quoted(buf*b,const char*s,size_t n){
    if(!s||!utf8((const unsigned char*)s,n)||lit(b,"\"")<0)return -1;
    for(size_t i=0;i<n;i++){unsigned char c=(unsigned char)s[i];char esc[7];
        if(c=='"'||c=='\\'){char pair[2]={'\\',(char)c};if(add(b,pair,2)<0)return -1;}
        else if(c<32){snprintf(esc,sizeof(esc),"\\u%04x",c);if(lit(b,esc)<0)return -1;}
        else if(add(b,&c,1)<0)return -1;
    }return lit(b,"\"");
}
static void whitespace(json*j){while(j->pos<j->len&&j->raw[j->pos]&&strchr(" \r\n\t",j->raw[j->pos]))j->pos++;}
static int hex4(json*j){int n=0;for(int i=0;i<4;i++){if(j->pos>=j->len)return -1;unsigned char c=j->raw[j->pos++];int v=c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:c>='A'&&c<='F'?c-'A'+10:-1;if(v<0)return -1;n=n*16+v;}return n;}
static char *string(json*j){
    if(j->pos>=j->len||j->raw[j->pos++]!='"')return NULL;
    size_t end=j->pos;int escaped=0;
    for(;end<j->len;end++){unsigned char c=j->raw[end];if(c=='"'&&!escaped)break;if(c=='\\'&&!escaped)escaped=1;else escaped=0;}
    if(end==j->len)return NULL;size_t cap=end-j->pos+1,k=0;char*out=malloc(cap);if(!out)return NULL;
    while(j->pos<j->len){unsigned char c=j->raw[j->pos++];
        if(c=='"'){out[k]=0;if(!utf8((unsigned char*)out,k)){free(out);return NULL;}return out;}
        if(c<32)break;
        if(c!='\\'){out[k++]=(char)c;continue;}
        if(j->pos==j->len)break;c=j->raw[j->pos++];
        if(c=='"'||c=='/'||c=='\\'){out[k++]=(char)c;continue;}
        const char *esc="bfnrt",*values="\b\f\n\r\t";const char*p=strchr(esc,c);
        if(p){out[k++]=values[p-esc];continue;}if(c!='u')break;
        int cp=hex4(j);if(cp<0||cp==0)break;
        if(cp>=0xd800&&cp<=0xdbff){if(j->pos+2>j->len||j->raw[j->pos++]!='\\'||j->raw[j->pos++]!='u')break;int lo=hex4(j);if(lo<0xdc00||lo>0xdfff)break;cp=0x10000+((cp-0xd800)<<10)+(lo-0xdc00);}
        else if(cp>=0xdc00&&cp<=0xdfff)break;
        if(cp<128)out[k++]=(char)cp;else if(cp<2048){out[k++]=(char)(0xc0|(cp>>6));out[k++]=(char)(0x80|(cp&63));}
        else if(cp<65536){out[k++]=(char)(0xe0|(cp>>12));out[k++]=(char)(0x80|((cp>>6)&63));out[k++]=(char)(0x80|(cp&63));}
        else {out[k++]=(char)(0xf0|(cp>>18));out[k++]=(char)(0x80|((cp>>12)&63));out[k++]=(char)(0x80|((cp>>6)&63));out[k++]=(char)(0x80|(cp&63));}
    }free(out);return NULL;
}
static int alloc_node(json*j,int type){
    if(j->used>=NODE_MAX)return -1;
    if(j->used==j->cap){size_t cap=j->cap?j->cap*2:64;node*p=realloc(j->nodes,cap*sizeof(node));if(!p)return -1;j->nodes=p;j->cap=cap;}
    int i=(int)j->used++;j->nodes[i]=(node){.type=type,.child=-1,.next=-1};return i;
}
static locale_t numeric_locale;
static pthread_once_t numeric_once=PTHREAD_ONCE_INIT;
static void init_numeric_locale(void){numeric_locale=newlocale(LC_NUMERIC_MASK,"C",(locale_t)0);}
static int parse(json*j,int depth){
    whitespace(j);if(depth>32||j->pos>=j->len)return -1;char c=j->raw[j->pos];int x;
    if(c=='"'){char*s=string(j);if(!s)return -1;x=alloc_node(j,JSTR);if(x<0){free(s);return -1;}j->nodes[x].str=s;return x;}
    if(c=='{'||c=='['){j->pos++;int object=c=='{';x=alloc_node(j,object?JOBJ:JARR);if(x<0)return -1;int tail=-1;unsigned members=0;whitespace(j);
        if(j->pos<j->len&&j->raw[j->pos]==(object?'}':']')){j->pos++;return x;}
        while(j->pos<j->len){int key=-1;
            if(object){if(++members>128)return -1;whitespace(j);char*s=string(j);if(!s)return -1;
                for(int a=j->nodes[x].child;a>=0;){if(!strcmp(j->nodes[a].str,s)){free(s);return -1;}int v=j->nodes[a].next;a=v<0?-1:j->nodes[v].next;}
                key=alloc_node(j,JSTR);if(key<0){free(s);return -1;}j->nodes[key].str=s;whitespace(j);if(j->pos>=j->len||j->raw[j->pos++]!=':')return -1;}
            int v=parse(j,depth+1);if(v<0)return -1;int first=object?key:v;
            if(tail<0)j->nodes[x].child=first;else j->nodes[tail].next=first;
            if(object)j->nodes[key].next=v;tail=v;whitespace(j);
            if(j->pos>=j->len)return -1;char end=j->raw[j->pos++];if(end==(object?'}':']'))return x;if(end!=',')return -1;
        }return -1;
    }
    const char*words[]={"true","false","null"};int types[]={JTRUE,JFALSE,JNULL};
    for(int k=0;k<3;k++){size_t n=strlen(words[k]);if(j->len-j->pos>=n&&!memcmp(j->raw+j->pos,words[k],n)){j->pos+=n;return alloc_node(j,types[k]);}}
    size_t start=j->pos;if(c=='-')j->pos++;if(j->pos>=j->len)return -1;
    if(j->raw[j->pos]=='0')j->pos++;else{if(j->raw[j->pos]<'1'||j->raw[j->pos]>'9')return -1;while(j->pos<j->len&&isdigit((unsigned char)j->raw[j->pos]))j->pos++;}
    if(j->pos<j->len&&j->raw[j->pos]=='.'){j->pos++;size_t a=j->pos;while(j->pos<j->len&&isdigit((unsigned char)j->raw[j->pos]))j->pos++;if(a==j->pos)return -1;}
    if(j->pos<j->len&&(j->raw[j->pos]=='e'||j->raw[j->pos]=='E')){j->pos++;if(j->pos<j->len&&(j->raw[j->pos]=='+'||j->raw[j->pos]=='-'))j->pos++;size_t a=j->pos;while(j->pos<j->len&&isdigit((unsigned char)j->raw[j->pos]))j->pos++;if(a==j->pos)return -1;}
    if(j->pos-start>128)return -1;char num[129];memcpy(num,j->raw+start,j->pos-start);num[j->pos-start]=0;char*end;pthread_once(&numeric_once,init_numeric_locale);if(!numeric_locale)return -1;errno=0;double d=strtod_l(num,&end,numeric_locale);if(*end||!isfinite(d)||errno==ERANGE)return -1;x=alloc_node(j,JNUM);if(x>=0){j->nodes[x].number=d;j->nodes[x].integer=!strchr(num,'.')&&!strchr(num,'e')&&!strchr(num,'E');}return x;
}
static void json_free(json*j){if(!j)return;for(size_t i=0;i<j->used;i++)free(j->nodes[i].str);free(j->nodes);free(j->raw);memset(j,0,sizeof(*j));}
static int json_parse(json*j,char*raw,size_t n){memset(j,0,sizeof(*j));j->raw=raw;j->len=n;int root=parse(j,0);whitespace(j);return root==0&&j->pos==n&&j->nodes[0].type==JOBJ?0:-1;}
static int field(json*j,int obj,const char*key){if(obj<0||j->nodes[obj].type!=JOBJ)return -1;for(int k=j->nodes[obj].child;k>=0;){int v=j->nodes[k].next;if(!strcmp(j->nodes[k].str,key))return v;k=v<0?-1:j->nodes[v].next;}return -1;}
static const char*strfield(json*j,int obj,const char*key){int x=field(j,obj,key);return x>=0&&j->nodes[x].type==JSTR?j->nodes[x].str:NULL;}
static int numberfield(json*j,int obj,const char*key,size_t*out){int x=field(j,obj,key);if(x<0||j->nodes[x].type!=JNUM||!j->nodes[x].integer||j->nodes[x].number<0||j->nodes[x].number>=(double)SIZE_MAX||floor(j->nodes[x].number)!=j->nodes[x].number)return -1;*out=(size_t)j->nodes[x].number;return 0;}
static int copyfield(json*j,int obj,const char*key,char*dest,size_t cap){const char*s=strfield(j,obj,key);if(!s||!*s||strlen(s)>=cap)return -1;strcpy(dest,s);return 0;}
static int matchfield(json*j,int obj,const char*key,const char*want){const char*s=strfield(j,obj,key);return s&&!strcmp(s,want);}
static int waitfd(int fd,short events,double deadline){for(;;){double left=deadline-now();if(left<=0)return 0;struct pollfd p={.fd=fd,.events=events};int n=poll(&p,1,(int)ceil(left*1000));if(n<0&&errno==EINTR)continue;if(n<=0)return n;return p.revents&events?1:-1;}}
static int transfer(int fd,void*data,size_t len,int writing,double deadline){size_t pos=0;while(pos<len){int r=waitfd(fd,writing?POLLOUT:POLLIN,deadline);if(r<=0)return r;ssize_t n=writing?send(fd,(char*)data+pos,len-pos,MSG_NOSIGNAL|MSG_DONTWAIT):recv(fd,(char*)data+pos,len-pos,MSG_DONTWAIT);if(n<0&&(errno==EINTR||errno==EAGAIN))continue;if(n<=0)return -1;pos+=(size_t)n;}return 1;}
static void broken(si_client*c){shutdown(c->fd,SHUT_RDWR);}
static int write_frame(si_client*c,const char*raw,size_t n,double deadline,si_error*e){
    if(lock_until(&c->send,deadline)<0)return fail(e,"DEADLINE_EXCEEDED","Client deadline elapsed",1);
    uint32_t size=htonl((uint32_t)n);int r=transfer(c->fd,&size,4,1,deadline);if(r==1)r=transfer(c->fd,(void*)raw,n,1,deadline);pthread_mutex_unlock(&c->send);
    if(r!=1){broken(c);return fail(e,r==0?"DEADLINE_EXCEEDED":"CONNECTION_LOST","Request transmission failed",1);}return 0;
}
static int envelope(json*j,const char*id,si_client*c,int*data,si_error*e){
    size_t version;const char*rid=strfield(j,0,"request_id"),*instance=strfield(j,0,"server_instance_id");
    if(numberfield(j,0,"version",&version)<0||version!=(size_t)c->version||!rid||!instance||!*instance||strlen(instance)>256)return proto(e);
    const char *allowed[]={"version","request_id","ok","data","error","server_instance_id",c->version==2?"catalogue_generation":"registry_revision"};
    for(int k=j->nodes[0].child;k>=0;){int valid=0;for(size_t a=0;a<7;a++)if(!strcmp(j->nodes[k].str,allowed[a]))valid=1;if(!valid)return proto(e);int v=j->nodes[k].next;k=j->nodes[v].next;}
    if(*c->instance&&strcmp(c->instance,instance))return fail(e,"STALE_SERVER_INSTANCE","Server identity changed",0);strcpy(c->instance,instance);
    int revision=field(j,0,c->version==2?"catalogue_generation":"registry_revision");if(revision<0||(j->nodes[revision].type!=JSTR&&j->nodes[revision].type!=JNUM))return proto(e);
    if(c->version==2){size_t generation;if(numberfield(j,0,"catalogue_generation",&generation)<0||generation<1||generation>9007199254740991ULL)return proto(e);}
    if(strcmp(rid,id))return c->version==2?proto(e):1; /* Cancellation acknowledgements or late results. */
    int ok=field(j,0,"ok");if(ok<0)return proto(e);
    if(j->nodes[ok].type==JTRUE){*data=field(j,0,"data");return *data>=0&&j->nodes[*data].type==JOBJ&&field(j,0,"error")<0?0:proto(e);}
    if(j->nodes[ok].type!=JFALSE||field(j,0,"data")>=0)return proto(e);
    int err=field(j,0,"error");const char*code=strfield(j,err,"code"),*message=strfield(j,err,"message");int retry=field(j,err,"retryable");
    if(!code||!*code||strlen(code)>64||!message||strlen(message)>512||retry<0||(j->nodes[retry].type!=JTRUE&&j->nodes[retry].type!=JFALSE))return proto(e);
    for(int k=j->nodes[err].child;k>=0;){const char*name=j->nodes[k].str;if(strcmp(name,"code")&&strcmp(name,"message")&&strcmp(name,"retryable")&&strcmp(name,"retry_after_ms")&&(c->version!=2||strcmp(name,"stage")))return proto(e);int v=j->nodes[k].next;k=j->nodes[v].next;}
    fail(e,code,message,j->nodes[retry].type==JTRUE);size_t ms=0;
    if(field(j,err,"retry_after_ms")>=0&&(numberfield(j,err,"retry_after_ms",&ms)<0||ms>60000))return proto(e);if(e)e->retry_after_ms=(uint32_t)ms;return -1;
}
static int rpc_once(si_client*c,const char*method,const char*params,double deadline,json*out,int*data,si_error*e){
    char id[64];pthread_mutex_lock(&c->state);snprintf(id,sizeof(id),"c%lu",++c->sequence);strcpy(c->active,id);c->cancelled=0;pthread_mutex_unlock(&c->state);
    buf b={0};char prefix[200];int ms=(int)((deadline-now())*1000);if(ms<1)return fail(e,"DEADLINE_EXCEEDED","Client deadline elapsed",1);
    snprintf(prefix,sizeof(prefix),"{\"version\":%d,\"request_id\":\"%s\",\"method\":\"%s\",\"timeout_ms\":%d,\"params\":",c->version,id,method,c->version==2&&ms>30000?30000:ms);
    if(lit(&b,prefix)<0||lit(&b,params)<0||lit(&b,"}")<0){free(b.s);return fail(e,"INPUT_TOO_LARGE","Request exceeds wire limit",0);}
    int r=write_frame(c,b.s,b.n,deadline,e);free(b.s);if(r<0)return r;
    for(;;){uint32_t len;r=transfer(c->fd,&len,4,0,deadline);if(r!=1){broken(c);return fail(e,r==0?"DEADLINE_EXCEEDED":"CONNECTION_LOST","Response did not arrive",1);}size_t n=ntohl(len);
        if(n<1||n>RES_MAX){broken(c);return proto(e);}char*raw=malloc(n+1);if(!raw)return fail(e,"RESOURCE_EXHAUSTED","Cannot allocate response",0);
        r=transfer(c->fd,raw,n,0,deadline);if(r!=1){free(raw);broken(c);return fail(e,r==0?"DEADLINE_EXCEEDED":"CONNECTION_LOST","Incomplete response",1);}raw[n]=0;
        if(json_parse(out,raw,n)<0){json_free(out);broken(c);return proto(e);}r=envelope(out,id,c,data,e);if(r==1){json_free(out);continue;}return r;
    }
}
static int rpc(si_client*c,const char*method,const char*params,double deadline,json*out,int*data,si_error*e){
    si_error local={0};if(!e)e=&local;
    if(lock_until(&c->call,deadline)<0)return fail(e,"DEADLINE_EXCEEDED","Client deadline elapsed",1);
    int r=-1;for(int attempt=0;attempt<3;attempt++){r=rpc_once(c,method,params,deadline,out,data,e);if(r==0)break;
        pthread_mutex_lock(&c->state);int cancelled=c->cancelled;pthread_mutex_unlock(&c->state);
        if(!e->retryable||cancelled||attempt==2||!strcmp(e->code,"CONNECTION_LOST")||!strcmp(e->code,"DEADLINE_EXCEEDED")||!strcmp(e->code,"PROTOCOL_ERROR")||!strcmp(e->code,"STALE_SERVER_INSTANCE"))break;
        double delay=fmax(0.025*(1<<attempt),e->retry_after_ms/1000.0);if(now()+delay>=deadline)break;
        json_free(out);struct timespec ts={(time_t)delay,(long)((delay-floor(delay))*1e9)};nanosleep(&ts,NULL);
    }
    pthread_mutex_lock(&c->state);*c->active=0;pthread_mutex_unlock(&c->state);pthread_mutex_unlock(&c->call);return r;
}
static int pair(buf*b,const char*key,const char*value){return quoted(b,key,strlen(key))<0||lit(b,":")<0||quoted(b,value,strlen(value))<0?-1:0;}
static int connect_version(const char*path,uint32_t timeout,si_client**out,si_error*e,int version){
    if(!out||timeout_valid(timeout,e)<0)return -1;*out=NULL;if(!path)path=SI_DEFAULT_SOCKET;
    if(strlen(path)>=sizeof(((struct sockaddr_un*)0)->sun_path))return fail(e,"INVALID_ARGUMENT","Socket path too long",0);
    si_client*c=calloc(1,sizeof(*c));if(!c)return fail(e,"RESOURCE_EXHAUSTED","Cannot allocate client",0);
    c->version=1;
    c->fd=socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC|SOCK_NONBLOCK,0);if(c->fd<0){free(c);return fail(e,"CONNECTION_LOST","Cannot create socket",1);}
    pthread_mutex_init(&c->call,NULL);pthread_mutex_init(&c->send,NULL);pthread_mutex_init(&c->state,NULL);
    struct sockaddr_un address={.sun_family=AF_UNIX};strcpy(address.sun_path,path);double deadline=now()+timeout/1000.0;
    int r=connect(c->fd,(struct sockaddr*)&address,sizeof(address));if(r<0&&errno==EINPROGRESS){r=waitfd(c->fd,POLLOUT,deadline);int err=0;socklen_t n=sizeof(err);if(r==1&&getsockopt(c->fd,SOL_SOCKET,SO_ERROR,&err,&n)==0&&!err)r=0;else r=-1;}
    if(r<0){si_disconnect(c);return fail(e,"CONNECTION_LOST","Cannot connect to inference service",1);}
    json j={0};int data;r=rpc(c,"hello",version==2?"{\"versions\":[2,1]}":"{\"versions\":[1]}",deadline,&j,&data,e);size_t v=0;
    if(r==0){if(version==2){if(numberfield(&j,data,"protocol_version",&v)<0)r=proto(e);}else if(numberfield(&j,data,"version",&v)<0&&numberfield(&j,data,"selected_version",&v)<0)r=proto(e);}
    if(r==0&&v!=(size_t)version)r=proto(e);json_free(&j);
    if(r<0){si_disconnect(c);return -1;}c->version=version;*out=c;return 0;
}
int si_connect(const char*path,uint32_t timeout,si_client**out,si_error*e){return connect_version(path,timeout,out,e,1);}
int si_v2_connect(const char*path,uint32_t timeout,si_client**out,si_error*e){return connect_version(path,timeout,out,e,2);}
int si_acquire(si_client*c,const char*profile,const char*placement,const char*service,uint32_t timeout,si_model**out,si_error*e){
    return si_acquire_ex(c,profile,placement,service,NULL,NULL,timeout,out,e);
}
int si_acquire_ex(si_client*c,const char*profile,const char*placement,const char*service,const char*device_kind,const char*graph_fallback,uint32_t timeout,si_model**out,si_error*e){
    if(!c||!out||!profile||strlen(profile)>256||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid acquire arguments",0);*out=NULL;
    if(!placement)placement="auto";if(!service)service="interactive";double deadline=now()+timeout/1000.0;buf b={0};json j={0};int data,r=-1;
    si_model*m=calloc(1,sizeof(*m));if(!m)return fail(e,"RESOURCE_EXHAUSTED","Cannot allocate model",0);m->client=c;
    char resolved[257];
    if(strncmp(profile,"sha256:",7)){
        if(lit(&b,"{")<0||pair(&b,"name",profile)<0||lit(&b,"}")<0)goto invalid;
        if(rpc(c,"resolve_profile",b.s,deadline,&j,&data,e)<0)goto done;
        if(copyfield(&j,data,"profile_id",resolved,sizeof(resolved))<0||strlen(resolved)!=71||strncmp(resolved,"sha256:",7))goto bad;
        profile=resolved;json_free(&j);free(b.s);b=(buf){0};
    }
    strcpy(m->profile,profile);
    if(lit(&b,"{")<0||pair(&b,"profile_id",profile)<0||lit(&b,"}")<0)goto invalid;
    if(rpc(c,"describe_profile",b.s,deadline,&j,&data,e)<0)goto done;int contract=field(&j,data,"contract");if(contract<0)contract=field(&j,data,"profile");if(contract<0)contract=data;
    m->tensor_task=matchfield(&j,contract,"task","onnx_tensor");
    m->description_json=strdup(j.raw);if(!m->description_json)goto invalid;
    if(!m->tensor_task){
    if(numberfield(&j,contract,"dimension",&m->dimension)<0||m->dimension<1||m->dimension>4096)goto bad;
    if(copyfield(&j,contract,"dtype",m->dtype,sizeof(m->dtype))<0&&copyfield(&j,contract,"output_dtype",m->dtype,sizeof(m->dtype))<0)goto bad;
    if(copyfield(&j,contract,"normalization",m->normalization,sizeof(m->normalization))<0&&copyfield(&j,contract,"output_normalization",m->normalization,sizeof(m->normalization))<0)goto bad;
    if(strcmp(m->dtype,"float32")||(strcmp(m->normalization,"l2")&&strcmp(m->normalization,"none")))goto bad;
    m->norm_tolerance=0.001;int reference=field(&j,contract,"reference"),tolerance=field(&j,reference,"norm_tolerance");
    if(tolerance>=0){if(j.nodes[tolerance].type!=JNUM||j.nodes[tolerance].number<=0||j.nodes[tolerance].number>0.01)goto bad;m->norm_tolerance=j.nodes[tolerance].number;}
    }
    json_free(&j);free(b.s);b=(buf){0};
    if(lit(&b,"{")<0||pair(&b,"profile_id",profile)<0||lit(&b,",")<0||pair(&b,"placement",placement)<0||lit(&b,",")<0||pair(&b,"service_class",service)<0)goto invalid;
    if(device_kind&&(lit(&b,",")<0||pair(&b,"device_kind",device_kind)<0))goto invalid;
    if(graph_fallback&&(lit(&b,",")<0||pair(&b,"cpu_graph_fallback",graph_fallback)<0))goto invalid;
    if(lit(&b,"}")<0)goto invalid;
    if(rpc(c,"acquire",b.s,deadline,&j,&data,e)<0)goto done;
    if(!matchfield(&j,data,"profile_id",profile)||copyfield(&j,data,"lease",m->lease,sizeof(m->lease))<0||copyfield(&j,data,"bundle_id",m->bundle,sizeof(m->bundle))<0||copyfield(&j,data,"execution_id",m->execution,sizeof(m->execution))<0)goto bad;
    *out=m;m=NULL;r=0;goto done;
invalid:fail(e,"INVALID_ARGUMENT","Invalid acquire arguments",0);goto done;
bad:proto(e);
done:json_free(&j);free(b.s);if(m){free(m->description_json);free(m);}return r;
}
int si_embed_utf8(si_model*m,const char*purpose,const char*const*texts,const size_t*lengths,size_t count,uint32_t timeout,si_result**out,si_error*e){
    if(!out||!m||!texts||!lengths||!purpose||!count||count>32||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid embedding arguments",0);*out=NULL;
    if(m->tensor_task)return fail(e,"PROFILE_MISMATCH","Use tensor run for this profile",0);
    if(m->released)return fail(e,"LEASE_EXPIRED","Model lease has been released",0);
    if(strcmp(purpose,"query")&&strcmp(purpose,"document"))return fail(e,"INVALID_ARGUMENT","Invalid embedding purpose",0);
    buf b={0};json j={0};int data,r=-1;si_result*result=NULL;double deadline=now()+timeout/1000.0;
    if(lit(&b,"{")<0||pair(&b,"lease",m->lease)<0||lit(&b,",")<0||pair(&b,"profile_id",m->profile)<0||lit(&b,",")<0||pair(&b,"purpose",purpose)<0||lit(&b,",\"texts\":[")<0)goto input;
    for(size_t i=0;i<count;i++){if(!texts[i]||!lengths[i]||lengths[i]>65536)goto input;int nonwhite=0;for(size_t k=0;k<lengths[i];k++)if(!isspace((unsigned char)texts[i][k]))nonwhite=1;if(!nonwhite)goto input;
        if((i&&lit(&b,",")<0)||quoted(&b,texts[i],lengths[i])<0)goto input;}
    if(lit(&b,"]}")<0)goto input;if(rpc(m->client,"embed",b.s,deadline,&j,&data,e)<0)goto done;
    size_t dimension;if(!matchfield(&j,data,"profile_id",m->profile)||!matchfield(&j,data,"bundle_id",m->bundle)||!matchfield(&j,data,"execution_id",m->execution)||!matchfield(&j,data,"purpose",purpose)||!matchfield(&j,data,"dtype",m->dtype)||!matchfield(&j,data,"normalization",m->normalization)||numberfield(&j,data,"dimension",&dimension)<0||dimension!=m->dimension)goto bad;
    int rows=field(&j,data,"vectors");if(rows<0||j.nodes[rows].type!=JARR)goto bad;
    int counts=field(&j,data,"token_counts"),truncated=field(&j,data,"truncated_tokens");if(truncated<0)truncated=field(&j,data,"truncation_counts");
    if(counts<0||truncated<0||j.nodes[counts].type!=JARR||j.nodes[truncated].type!=JARR)goto bad;
    int arrays[2]={counts,truncated};double total_tokens=0;
    for(int k=0;k<2;k++){size_t items=0;for(int a=j.nodes[arrays[k]].child;a>=0;a=j.nodes[a].next,items++){
        double n=j.nodes[a].number;if(j.nodes[a].type!=JNUM||!j.nodes[a].integer||n<0||n>8192||floor(n)!=n)goto bad;
        if(k==1&&!strcmp(purpose,"document")&&n>0)goto bad;total_tokens+=n;
    }if(items!=count)goto bad;}if(total_tokens>8192)goto bad;
    result=calloc(1,sizeof(*result));if(!result)goto memory;result->vectors=calloc(count*dimension,sizeof(float));if(!result->vectors)goto memory;
    size_t row=0;for(int a=j.nodes[rows].child;a>=0;a=j.nodes[a].next,row++){
        if(row>=count||j.nodes[a].type!=JARR)goto bad;size_t col=0;double norm=0;
        for(int v=j.nodes[a].child;v>=0;v=j.nodes[v].next,col++){double d=j.nodes[v].number;if(col>=dimension||j.nodes[v].type!=JNUM||fabs(d)>FLT_MAX)goto bad;float f=(float)d;result->vectors[row*dimension+col]=f;norm+=(double)f*f;}
        if(col!=dimension||(!strcmp(m->normalization,"l2")&&fabs(sqrt(norm)-1)>m->norm_tolerance))goto bad;
    }if(row!=count)goto bad;
    result->rows=count;result->dimension=dimension;strcpy(result->profile_id,m->profile);strcpy(result->bundle_id,m->bundle);strcpy(result->execution_id,m->execution);strcpy(result->server_instance_id,m->client->instance);strcpy(result->purpose,purpose);strcpy(result->dtype,m->dtype);strcpy(result->normalization,m->normalization);
    result->receipt_json=strdup(j.raw);if(!result->receipt_json)goto memory;*out=result;result=NULL;r=0;goto done;
input:fail(e,"INPUT_TOO_LARGE","Invalid UTF-8, empty text or request limit exceeded",0);goto done;
memory:fail(e,"RESOURCE_EXHAUSTED","Cannot allocate embeddings",0);goto done;
bad:proto(e);
done:json_free(&j);free(b.s);si_result_free(result);return r;
}
static int lease_call(si_model*m,const char*method,uint32_t timeout,si_error*e){
    if(!m||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid lease arguments",0);buf b={0};json j={0};int data,r=-1;
    if(lit(&b,"{")<0||pair(&b,"lease",m->lease)<0||lit(&b,"}")<0)proto(e);else r=rpc(m->client,method,b.s,now()+timeout/1000.0,&j,&data,e);json_free(&j);free(b.s);return r;
}
int si_release(si_model*m,uint32_t timeout,si_error*e){if(!m)return fail(e,"INVALID_ARGUMENT","Invalid model",0);if(m->released)return 0;int r=lease_call(m,"release",timeout,e);if(r==0)m->released=1;return r;}
int si_renew(si_model*m,uint32_t timeout,si_error*e){return lease_call(m,"renew",timeout,e);}
int si_cancel(si_client*c,uint32_t timeout,si_error*e){
    if(!c||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid cancellation arguments",0);char active[64],id[64];pthread_mutex_lock(&c->state);strcpy(active,c->active);snprintf(id,sizeof(id),"cancel%lu",++c->sequence);c->cancelled=1;pthread_mutex_unlock(&c->state);if(!*active)return 0;
    char payload[400];int n=snprintf(payload,sizeof(payload),"{\"version\":1,\"request_id\":\"%s\",\"method\":\"cancel\",\"timeout_ms\":%u,\"params\":{\"request_id\":\"%s\"}}",id,timeout,active);return write_frame(c,payload,(size_t)n,now()+timeout/1000.0,e);
}
void si_model_free(si_model*m){if(m){free(m->description_json);free(m);}}
void si_result_free(si_result*r){if(r){free(r->vectors);free(r->receipt_json);free(r);}}
void si_disconnect(si_client*c){if(c){shutdown(c->fd,SHUT_RDWR);close(c->fd);pthread_mutex_destroy(&c->call);pthread_mutex_destroy(&c->send);pthread_mutex_destroy(&c->state);free(c);}}

static int tensor_spec(json *description, int schema, const si_tensor *tensor) {
    int spec=field(description,schema,tensor->name);
    const char *dtype=tensor->dtype==SI_FLOAT32?"float32":tensor->dtype==SI_INT64?"int64":"";
    if(spec<0||!matchfield(description,spec,"dtype",dtype))return -1;
    int dims=field(description,spec,"shape");
    if(dims<0||description->nodes[dims].type!=JARR)return -1;
    size_t rank=0;
    for(int dim=description->nodes[dims].child;dim>=0;dim=description->nodes[dim].next,rank++) {
        if(rank>=tensor->rank)return -1;
        double lo,hi;
        if(description->nodes[dim].type==JNUM){lo=hi=description->nodes[dim].number;}
        else if(description->nodes[dim].type==JARR){
            int a=description->nodes[dim].child,b=a<0?-1:description->nodes[a].next;
            if(a<0||b<0||description->nodes[b].next>=0||description->nodes[a].type!=JNUM||description->nodes[b].type!=JNUM)return -1;
            lo=description->nodes[a].number;hi=description->nodes[b].number;
        }else return -1;
        if(tensor->shape[rank]<lo||tensor->shape[rank]>hi)return -1;
    }
    return rank==tensor->rank?0:-1;
}
static size_t object_size(json *j,int object) {
    if(object<0||j->nodes[object].type!=JOBJ)return SIZE_MAX;
    size_t n=0;for(int k=j->nodes[object].child;k>=0;){int v=j->nodes[k].next;if(v<0)return SIZE_MAX;k=j->nodes[v].next;n++;}return n;
}
void si_tensor_result_free(si_tensor_result *r) {
    if(!r)return;
    for(size_t i=0;i<r->count;i++)free(r->tensors[i].values);
    free(r->tensors);free(r->receipt_json);free(r);
}
int si_run(si_model *m,const si_tensor *inputs,size_t count,uint32_t timeout,si_tensor_result **out,si_error *e) {
    if(!out||!m||!inputs||!count||count>16||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid tensor request",0);
    *out=NULL;
    if(m->released)return fail(e,"LEASE_EXPIRED","Model released",0);
    if(!m->tensor_task)return fail(e,"PROFILE_MISMATCH","Generic run cannot bypass embedding preprocessing",0);
    double deadline=now()+timeout/1000.0;
    json description={0},response={0};buf b={0};si_tensor_result *result=NULL;int data,r=-1;
    char *raw=strdup(m->description_json);if(!raw)goto memory;
    if(json_parse(&description,raw,strlen(raw))<0)goto bad;
    int contract=field(&description,field(&description,0,"data"),"contract");
    int schema=field(&description,contract,"inputs");
    if(object_size(&description,schema)!=count)goto input;
    if(lit(&b,"{")<0||pair(&b,"lease",m->lease)<0||lit(&b,",")<0||pair(&b,"profile_id",m->profile)<0||lit(&b,",\"tensors\":{")<0)goto input;
    size_t bytes=0;
    for(size_t i=0;i<count;i++) {
        const si_tensor *t=&inputs[i];size_t elements=1;
        if(!memchr(t->name,0,sizeof(t->name))||!t->name[0]||!t->values||!t->rank||t->rank>8||(t->dtype!=SI_FLOAT32&&t->dtype!=SI_INT64))goto input;
        for(size_t j=0;j<i;j++)if(!strcmp(inputs[j].name,t->name))goto input;
        for(size_t d=0;d<t->rank;d++){if(!t->shape[d]||t->shape[d]>131072/elements)goto input;elements*=t->shape[d];}
        bytes+=elements*(t->dtype==SI_FLOAT32?4:8);
        if(elements!=t->count||bytes>1048576||tensor_spec(&description,schema,t)<0)goto input;
        if((i&&lit(&b,",")<0)||quoted(&b,t->name,strlen(t->name))<0||lit(&b,":{")<0||pair(&b,"dtype",t->dtype==SI_FLOAT32?"float32":"int64")<0||lit(&b,",\"shape\":[")<0)goto input;
        char number[96];
        for(size_t d=0;d<t->rank;d++){snprintf(number,sizeof(number),"%zu",t->shape[d]);if((d&&lit(&b,",")<0)||lit(&b,number)<0)goto input;}
        if(lit(&b,"],\"values\":[")<0)goto input;
        for(size_t v=0;v<t->count;v++){
            if(t->dtype==SI_FLOAT32){float f=((const float*)t->values)[v];if(!isfinite(f))goto input;
                pthread_once(&numeric_once,init_numeric_locale);if(!numeric_locale)goto input;
                locale_t old=uselocale(numeric_locale);snprintf(number,sizeof(number),"%.9g",(double)f);uselocale(old);
            }else{int64_t x=((const int64_t*)t->values)[v];if(x>9007199254740991LL||x<-9007199254740991LL)goto input;snprintf(number,sizeof(number),"%lld",(long long)x);}
            if((v&&lit(&b,",")<0)||lit(&b,number)<0)goto input;
        }
        if(lit(&b,"]}")<0)goto input;
    }
    if(lit(&b,"}}")<0)goto input;
    if(rpc(m->client,"run",b.s,deadline,&response,&data,e)<0)goto done;
    if(!matchfield(&response,data,"profile_id",m->profile)||!matchfield(&response,data,"bundle_id",m->bundle)||!matchfield(&response,data,"execution_id",m->execution)||!matchfield(&response,data,"task","onnx_tensor"))goto bad;
    int outputs=field(&response,data,"outputs");schema=field(&description,contract,"outputs");
    size_t n=object_size(&response,outputs);if(!n||n>16||n!=object_size(&description,schema))goto bad;
    result=calloc(1,sizeof(*result));if(!result)goto memory;
    result->tensors=calloc(n,sizeof(si_tensor));if(!result->tensors)goto memory;result->count=n;
    size_t i=0;bytes=0;
    for(int key=response.nodes[outputs].child;key>=0;i++){
        int obj=response.nodes[key].next;si_tensor *t=&result->tensors[i];
        if(strlen(response.nodes[key].str)>128||object_size(&response,obj)!=3)goto bad;
        strcpy(t->name,response.nodes[key].str);
        if(matchfield(&response,obj,"dtype","float32"))t->dtype=SI_FLOAT32;else if(matchfield(&response,obj,"dtype","int64"))t->dtype=SI_INT64;else goto bad;
        int dims=field(&response,obj,"shape"),vals=field(&response,obj,"values");
        if(dims<0||vals<0||response.nodes[dims].type!=JARR||response.nodes[vals].type!=JARR)goto bad;
        t->count=1;
        for(int d=response.nodes[dims].child;d>=0;d=response.nodes[d].next){
            double v=response.nodes[d].number;if(t->rank>=8||response.nodes[d].type!=JNUM||!response.nodes[d].integer||v<1||v>131072/t->count)goto bad;
            t->shape[t->rank++]=(size_t)v;t->count*=(size_t)v;
        }
        if(!t->rank||tensor_spec(&description,schema,t)<0)goto bad;
        size_t item=t->dtype==SI_FLOAT32?sizeof(float):sizeof(int64_t);bytes+=t->count*item;if(bytes>1048576)goto bad;
        t->values=calloc(t->count,item);if(!t->values)goto memory;
        size_t v=0;
        for(int a=response.nodes[vals].child;a>=0;a=response.nodes[a].next,v++){
            if(v>=t->count||response.nodes[a].type!=JNUM)goto bad;
            double x=response.nodes[a].number;
            if(t->dtype==SI_FLOAT32){if(fabs(x)>FLT_MAX)goto bad;((float*)t->values)[v]=(float)x;}
            else{if(!response.nodes[a].integer||fabs(x)>9007199254740991.0)goto bad;((int64_t*)t->values)[v]=(int64_t)x;}
        }
        if(v!=t->count)goto bad;key=response.nodes[obj].next;
    }
    result->receipt_json=strdup(response.raw);if(!result->receipt_json)goto memory;
    *out=result;result=NULL;r=0;goto done;
input:fail(e,"INVALID_ARGUMENT","Tensor does not satisfy bounded model contract",0);goto done;
memory:fail(e,"RESOURCE_EXHAUSTED","Tensor allocation failed",0);goto done;
bad:proto(e);
done:json_free(&description);json_free(&response);free(b.s);si_tensor_result_free(result);return r;
}

/* ABI-additive protocol-2 operations. The JSON parser enforces strict UTF-8,
 * finite bounded numbers, duplicate-key rejection and nesting/node limits. */
int si_v2_call(si_client*c,const char*method,const char*params,size_t length,uint32_t timeout,char**out,si_error*e){
    if(out)*out=NULL;
    if(!c||c->version!=2||!method||!params||!out||length>REQ_MAX-256||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid protocol-2 call",0);
    size_t mn=strlen(method);if(!mn||mn>64)return fail(e,"INVALID_ARGUMENT","Invalid method",0);
    for(size_t i=0;i<mn;i++)if(!((method[i]>='a'&&method[i]<='z')||method[i]=='.'||method[i]=='_'))return fail(e,"INVALID_ARGUMENT","Invalid method",0);
    char*copy=malloc(length+1);if(!copy)return fail(e,"RESOURCE_EXHAUSTED","Cannot allocate request",0);
    memcpy(copy,params,length);copy[length]=0;json input={0};
    if(memchr(copy,0,length)||json_parse(&input,copy,length)<0){json_free(&input);return fail(e,"INVALID_ARGUMENT","Expected a strict JSON parameter object",0);}
    json reply={0};int data;int result=rpc(c,method,copy,now()+timeout/1000.0,&reply,&data,e);
    if(result==0){*out=reply.raw;reply.raw=NULL;}
    json_free(&reply);json_free(&input);return result;
}
void si_v2_json_free(char*json_text){free(json_text);}

#include <sys/stat.h>
#include <sys/random.h>
static int v2_key(char value[33]){
    unsigned char raw[16];size_t done=0;while(done<sizeof(raw)){ssize_t n=getrandom(raw+done,sizeof(raw)-done,0);if(n<0&&errno==EINTR)continue;if(n<=0)return -1;done+=(size_t)n;}
    const char*hex="0123456789abcdef";for(size_t i=0;i<16;i++){value[2*i]=hex[raw[i]>>4];value[2*i+1]=hex[raw[i]&15];}value[32]=0;return 0;
}
static char *v2_base64(const unsigned char*bytes,size_t count){
    const char*alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char*out=malloc(4*((count+2)/3)+1);if(!out)return NULL;size_t j=0;
    for(size_t i=0;i<count;i+=3){unsigned v=(unsigned)bytes[i]<<16;if(i+1<count)v|=(unsigned)bytes[i+1]<<8;if(i+2<count)v|=bytes[i+2];out[j++]=alphabet[(v>>18)&63];out[j++]=alphabet[(v>>12)&63];out[j++]=i+1<count?alphabet[(v>>6)&63]:'=';out[j++]=i+2<count?alphabet[v&63]:'=';}
    out[j]=0;return out;
}
int si_v2_upload_path(si_client*c,const char*path,const char*hint,uint32_t timeout,char blob_id[67],si_error*e){
    if(blob_id)*blob_id=0;
    if(!c||c->version!=2||!path||!blob_id||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid upload arguments",0);
    if(!hint)hint="application/octet-stream";if(strlen(hint)>128)return fail(e,"INVALID_ARGUMENT","Media hint too long",0);
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);if(fd<0)return fail(e,"INVALID_ARGUMENT","Cannot open regular input file",0);
    struct stat before,after;int result=-1,data;json reply={0};buf params={0};unsigned char*chunk=NULL;char key[33];double deadline=now()+timeout/1000.0;
    if(fstat(fd,&before)||!S_ISREG(before.st_mode)||before.st_size<=0||before.st_size>64*1024*1024){fail(e,"INPUT_LIMIT","Encoded input exceeds regular file limit",0);goto done;}
    if(v2_key(key)<0){fail(e,"RESOURCE_EXHAUSTED","Cannot create upload key",0);goto done;}
    char number[80];snprintf(number,sizeof(number),"{\"encoded_bytes\":%lld,",(long long)before.st_size);
    if(lit(&params,number)<0||pair(&params,"media_type_hint",hint)<0||lit(&params,",")<0||pair(&params,"idempotency_key",key)<0||lit(&params,"}")<0)goto memory;
    if(rpc(c,"input.begin",params.s,deadline,&reply,&data,e)<0)goto done;
    if(copyfield(&reply,data,"blob_id",blob_id,67)<0){proto(e);goto done;}
    json_free(&reply);free(params.s);params=(buf){0};
    chunk=malloc(131072);if(!chunk)goto memory;
    off_t offset=0;
    while(offset<before.st_size){
        ssize_t n=read(fd,chunk,(size_t)(before.st_size-offset)>131072?131072:(size_t)(before.st_size-offset));if(n<0&&errno==EINTR)continue;if(n<=0){fail(e,"PROFILE_MISMATCH","Input changed during upload",0);goto done;}
        char*encoded=v2_base64(chunk,(size_t)n);if(!encoded)goto memory;
        snprintf(number,sizeof(number),",\"offset\":%lld,",(long long)offset);
        int bad=lit(&params,"{")<0||pair(&params,"blob_id",blob_id)<0||lit(&params,number)<0||pair(&params,"data_base64",encoded)<0||lit(&params,"}")<0;free(encoded);if(bad)goto memory;
        if(rpc(c,"input.chunk",params.s,deadline,&reply,&data,e)<0)goto done;
        size_t acknowledged;if(numberfield(&reply,data,"offset",&acknowledged)<0||acknowledged!=(size_t)(offset+n)){proto(e);goto done;}
        offset+=n;json_free(&reply);free(params.s);params=(buf){0};
    }
    if(fstat(fd,&after)||after.st_size!=before.st_size||after.st_mtim.tv_sec!=before.st_mtim.tv_sec||after.st_mtim.tv_nsec!=before.st_mtim.tv_nsec){fail(e,"PROFILE_MISMATCH","Input changed during upload",0);goto done;}
    snprintf(number,sizeof(number),",\"encoded_bytes\":%lld}",(long long)offset);
    if(lit(&params,"{")<0||pair(&params,"blob_id",blob_id)<0||lit(&params,number)<0)goto memory;
    if(rpc(c,"input.commit",params.s,deadline,&reply,&data,e)<0)goto done;
    if(!matchfield(&reply,data,"state","COMMITTED")){proto(e);goto done;}result=0;goto done;
memory:fail(e,"RESOURCE_EXHAUSTED","Cannot allocate bounded upload",0);
done:
    close(fd);free(chunk);free(params.s);json_free(&reply);
    if(result<0&&*blob_id){buf release={0};json ignored={0};int d;si_error discard;if(lit(&release,"{")==0&&pair(&release,"blob_id",blob_id)==0&&lit(&release,"}")==0&&now()<deadline)rpc(c,"input.release",release.s,deadline,&ignored,&d,&discard);free(release.s);json_free(&ignored);*blob_id=0;}
    return result;
}

static int v2_identity(const char*s){
    if(!s||strlen(s)!=71||strncmp(s,"sha256:",7))return 0;
    for(size_t i=7;i<71;i++)if(!strchr("0123456789abcdef",s[i]))return 0;return 1;
}
static int v2_job(const char*s){
    if(!s||strlen(s)<18||strlen(s)>66||strncmp(s,"j_",2))return 0;
    for(size_t i=2;s[i];i++)if(!((s[i]>='a'&&s[i]<='z')||(s[i]>='A'&&s[i]<='Z')||(s[i]>='0'&&s[i]<='9')||s[i]=='_'||s[i]=='-'))return 0;return 1;
}
void si_v2_result_free(si_v2_result*r){
    if(!r)return;free(r->values);free(r->text);free(r->response_json);
    if(r->segments)for(size_t i=0;i<r->segment_count;i++)free(r->segments[i].text);free(r->segments);free(r);
}
int si_v2_submit(si_client*c,const char*request,size_t length,uint32_t timeout,char job[67],si_error*e){
    if(job)*job=0;
    if(!c||c->version!=2||!request||!job||length>REQ_MAX-256||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid natural request",0);
    char*copy=malloc(length+1);if(!copy)return fail(e,"RESOURCE_EXHAUSTED","Cannot allocate request",0);
    memcpy(copy,request,length);copy[length]=0;json parsed={0};
    if(memchr(copy,0,length)||json_parse(&parsed,copy,length)<0){json_free(&parsed);return fail(e,"INVALID_ARGUMENT","Expected a strict natural request object",0);}
    char key[33];buf params={0};json reply={0};int data,result=-1;
    if(v2_key(key)<0||lit(&params,"{\"request\":")<0||add(&params,copy,length)<0||lit(&params,",")<0||pair(&params,"idempotency_key",key)<0||lit(&params,"}")<0){fail(e,"RESOURCE_EXHAUSTED","Cannot allocate request",0);goto done;}
    if(rpc(c,"infer.submit",params.s,now()+timeout/1000.0,&reply,&data,e)<0)goto done;
    if(copyfield(&reply,data,"job_id",job,67)<0||!v2_job(job)){*job=0;proto(e);broken(c);goto done;}result=0;
done:free(params.s);json_free(&reply);json_free(&parsed);return result;
}
static int v2_result_parse(json*j,int data,const char*expected,si_v2_result**out,si_error*e){
    si_v2_result*r=calloc(1,sizeof(*r));if(!r)return fail(e,"RESOURCE_EXHAUSTED","Cannot allocate result",0);
    int receipt=field(j,data,"receipt");
    if(copyfield(j,receipt,"model_id",r->model_id,sizeof(r->model_id))<0||strcmp(r->model_id,expected)||copyfield(j,receipt,"execution_id",r->execution_id,sizeof(r->execution_id))<0||!v2_identity(r->execution_id)||copyfield(j,receipt,"placement",r->placement,sizeof(r->placement))<0)goto bad;
    if(strcmp(r->placement,"cpu")&&strcmp(r->placement,"gpu")&&strcmp(r->placement,"npu"))goto bad;
    if(matchfield(j,data,"task","embedding")){
        r->task=SI_V2_EMBEDDING;
        if(numberfield(j,data,"dimension",&r->dimension)<0||r->dimension<1||r->dimension>4096||copyfield(j,receipt,"vector_space_id",r->vector_space_id,sizeof(r->vector_space_id))<0||!v2_identity(r->vector_space_id))goto bad;
        int vectors=field(j,data,"vectors");if(vectors<0||j->nodes[vectors].type!=JARR)goto bad;
        for(int row=j->nodes[vectors].child;row>=0;row=j->nodes[row].next)r->rows++;
        if(!r->rows||r->rows>32)goto bad;r->values=calloc(r->rows*r->dimension,sizeof(float));if(!r->values)goto memory;
        size_t index=0;
        for(int row=j->nodes[vectors].child;row>=0;row=j->nodes[row].next){
            if(j->nodes[row].type!=JARR)goto bad;size_t count=0;
            for(int v=j->nodes[row].child;v>=0;v=j->nodes[v].next){if(count++>=r->dimension||j->nodes[v].type!=JNUM||fabs(j->nodes[v].number)>FLT_MAX)goto bad;r->values[index++]=(float)j->nodes[v].number;}
            if(count!=r->dimension)goto bad;
        }
    }else if(matchfield(j,data,"task","scoring")){
        r->task=SI_V2_SCORING;r->dimension=1;int higher=field(j,data,"higher_is_better");if(higher<0||(j->nodes[higher].type!=JTRUE&&j->nodes[higher].type!=JFALSE)||!strfield(j,data,"meaning"))goto bad;int scores=field(j,data,"scores");if(scores<0||j->nodes[scores].type!=JARR)goto bad;
        for(int v=j->nodes[scores].child;v>=0;v=j->nodes[v].next)r->rows++;
        if(!r->rows||r->rows>128)goto bad;r->values=calloc(r->rows,sizeof(float));if(!r->values)goto memory;size_t i=0;
        for(int v=j->nodes[scores].child;v>=0;v=j->nodes[v].next){if(j->nodes[v].type!=JNUM||fabs(j->nodes[v].number)>FLT_MAX)goto bad;r->values[i++]=(float)j->nodes[v].number;}
    }else{
        const char*text=strfield(j,data,"text");if(!text||strlen(text)>262144)goto bad;r->text=strdup(text);if(!r->text)goto memory;
        if(matchfield(j,data,"task","generation")){
            r->task=SI_V2_GENERATION;int usage=field(j,data,"usage");
            if(numberfield(j,usage,"input_tokens",&r->input_tokens)<0||r->input_tokens<1||r->input_tokens>131072||numberfield(j,usage,"output_tokens",&r->output_tokens)<0||r->output_tokens>2048||copyfield(j,data,"finish_reason",r->finish_reason,sizeof(r->finish_reason))<0)goto bad;
            if(strcmp(r->finish_reason,"stop")&&strcmp(r->finish_reason,"length"))goto bad;
        }else if(matchfield(j,data,"task","transcription")){
            r->task=SI_V2_TRANSCRIPTION;int segments=field(j,data,"segments");
            if(segments>=0){
                if(j->nodes[segments].type!=JARR)goto bad;
                for(int v=j->nodes[segments].child;v>=0;v=j->nodes[v].next)r->segment_count++;
                if(r->segment_count>10000)goto bad;
                if(r->segment_count){r->segments=calloc(r->segment_count,sizeof(*r->segments));if(!r->segments)goto memory;}
                size_t i=0;double previous=0;
                for(int v=j->nodes[segments].child;v>=0;v=j->nodes[v].next){int start=field(j,v,"start_seconds"),end=field(j,v,"end_seconds");const char*words=strfield(j,v,"text");
                    if(start<0||end<0||!words||j->nodes[start].type!=JNUM||j->nodes[end].type!=JNUM)goto bad;
                    double a=j->nodes[start].number,b=j->nodes[end].number;if(a<previous||b<a||b>600.1)goto bad;previous=b;
                    r->segments[i]=(si_v2_segment){a,b,strdup(words)};if(!r->segments[i].text)goto memory;i++;
                }
            }
        }else goto bad;
    }
    r->response_json=strdup(j->raw);if(!r->response_json)goto memory;*out=r;return 0;
memory:si_v2_result_free(r);return fail(e,"RESOURCE_EXHAUSTED","Cannot allocate result",0);
bad:si_v2_result_free(r);return proto(e);
}
int si_v2_wait_result(si_client*c,const char*job,const char*expected,uint32_t timeout,si_v2_result**out,si_error*e){
    if(out)*out=NULL;
    if(!c||c->version!=2||!out||!v2_job(job)||!v2_identity(expected)||timeout<1||timeout>600000)return fail(e,"INVALID_ARGUMENT","Invalid job result arguments",0);
    double deadline=now()+timeout/1000.0;size_t revision=0;json reply={0};buf params={0};int data,result=-1;
    while(now()<deadline){
        char number[100];unsigned wait=(unsigned)fmax(0,fmin(20000,(deadline-now())*1000-500));snprintf(number,sizeof(number),",\"after_revision\":%zu,\"wait_ms\":%u}",revision,wait);
        if(lit(&params,"{")<0||pair(&params,"job_id",job)<0||lit(&params,number)<0){fail(e,"RESOURCE_EXHAUSTED","Cannot allocate job request",0);goto done;}
        if(rpc(c,"job.wait",params.s,deadline,&reply,&data,e)<0)goto done;
        if(!matchfield(&reply,data,"job_id",job)||!matchfield(&reply,data,"model_id",expected)||numberfield(&reply,data,"revision",&revision)<0){proto(e);broken(c);goto done;}
        int terminal=matchfield(&reply,data,"state","SUCCEEDED")||matchfield(&reply,data,"state","FAILED")||matchfield(&reply,data,"state","CANCELLED")||matchfield(&reply,data,"state","DEADLINE_EXCEEDED");
        json_free(&reply);free(params.s);params=(buf){0};if(!terminal)continue;
        if(lit(&params,"{")<0||pair(&params,"job_id",job)<0||lit(&params,"}")<0){fail(e,"RESOURCE_EXHAUSTED","Cannot allocate result request",0);goto done;}
        if(rpc(c,"job.result",params.s,deadline,&reply,&data,e)<0)goto done;
        result=v2_result_parse(&reply,data,expected,out,e);if(result<0)broken(c);goto done;
    }
    fail(e,"DEADLINE_EXCEEDED","Stopped waiting; daemon job may remain active",0);
done:free(params.s);json_free(&reply);return result;
}
int si_v2_job_cancel(si_client*c,const char*job,uint32_t timeout,si_error*e){
    if(!c||c->version!=2||!v2_job(job)||timeout_valid(timeout,e)<0)return fail(e,"INVALID_ARGUMENT","Invalid job cancellation",0);
    buf params={0};json reply={0};int data,result=-1;
    if(lit(&params,"{")<0||pair(&params,"job_id",job)<0||lit(&params,"}")<0){fail(e,"RESOURCE_EXHAUSTED","Cannot allocate cancellation",0);goto done;}
    result=rpc(c,"job.cancel",params.s,now()+timeout/1000.0,&reply,&data,e);
done:free(params.s);json_free(&reply);return result;
}
