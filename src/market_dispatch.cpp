// Dispatch on observed market prices. Same battery, grid and tie rule as
// dispatch.cpp, but prices are a realised half-hourly series and the feasible
// policy uses a price-state Markov chain estimated on earlier data only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
static constexpr double NEG=-1e100;
struct Grid {
 int n; std::vector<double> e; std::vector<std::vector<int>> to;
 Grid(double cap,double step){
  for(int i=0;i*step<cap-1e-9;i++) e.push_back(i*step);
  e.push_back(cap); n=e.size(); to.resize(n);
  for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(std::abs(e[i]-e[j])<=.5+1e-9) to[i].push_back(j);
 }
};
static inline double vol(double m,double eta){return m>=0?m*eta:m/eta;}

// T half-hours starting at half-hour 0 of a day; K price states.
// tr[h*K*K+k*K+l] = Pr(state l in half-hour h | state k in half-hour h-1).
// mean[h*K+k] = training mean price. prev[t] = state observed in t-1.
// lag=1: power for t is chosen before the price of t is known.
// lag=0: the price of t is observed before power is chosen.
extern "C" int run_feasible(int T,int K,double cap,double step,double eta,double wear,int lag,
 const double* tr,const double* mean,const double* price,const uint8_t* state,const uint8_t* prev,double* out){
 Grid g(cap,step); int n=g.n;
 // C[t][j][k]: expected continuation value from t+1 given energy j and state k in t.
 std::vector<double> C(size_t(T)*n*K), J(n*K), Jn(n*K,NEG);
 std::vector<uint8_t> pol(lag?size_t(T)*n*K:0);
 for(int k=0;k<K;k++) Jn[k]=0; // terminal energy must be zero
 for(int t=T-1;t>=0;t--){
  int h=t%48,h1=(h+1)%48; double* c=&C[size_t(t)*n*K];
  if(lag){
   for(int j=0;j<n;j++) for(int k=0;k<K;k++) c[j*K+k]=0;
   for(int k=0;k<K;k++){
    const double* q=&tr[(h*K+k)*K]; double pbar=0;
    for(int l=0;l<K;l++) pbar+=q[l]*mean[h*K+l];
    std::vector<double> ev(n);
    for(int j=0;j<n;j++){ double s=0; for(int l=0;l<K;l++) s+=q[l]*Jn[j*K+l]; ev[j]=s; }
    for(int i=0;i<n;i++){ double best=NEG; int bj=i;
     for(int j:g.to[i]){ double m=g.e[i]-g.e[j]; if(t==T-1&&j) continue;
      double v=pbar*vol(m,eta)-wear*std::max(m,0.)+ev[j];
      if(v>best+1e-8||(std::abs(v-best)<=1e-8&&std::abs(m)<std::abs(g.e[i]-g.e[bj])-1e-9)){best=v;bj=j;} }
     J[i*K+k]=best; pol[(size_t(t)*n+i)*K+k]=bj; }
   }
  } else {
   for(int j=0;j<n;j++) for(int k=0;k<K;k++){ double s=0;
    if(t==T-1) s=j?NEG:0; else { const double* q=&tr[(h1*K+k)*K]; for(int l=0;l<K;l++) s+=q[l]*Jn[j*K+l]; }
    c[j*K+k]=s; }
   for(int k=0;k<K;k++) for(int i=0;i<n;i++){ double best=NEG;
    for(int j:g.to[i]){ double m=g.e[i]-g.e[j]; best=std::max(best,mean[h*K+k]*vol(m,eta)-wear*std::max(m,0.)+c[j*K+k]); }
    J[i*K+k]=best; }
  }
  Jn.swap(J);
 }
 int i=0; double gross=0,dis=0;
 for(int t=0;t<T;t++){ int j;
  if(lag) j=pol[(size_t(t)*n+i)*K+prev[t]];
  else { double best=NEG; j=i; const double* c=&C[size_t(t)*n*K];
   for(int b:g.to[i]){ double m=g.e[i]-g.e[b]; double v=price[t]*vol(m,eta)-wear*std::max(m,0.)+c[b*K+state[t]];
    if(v>best+1e-8||(std::abs(v-best)<=1e-8&&std::abs(m)<std::abs(g.e[i]-g.e[j])-1e-9)){best=v;j=b;} } }
  double m=g.e[i]-g.e[j]; if(std::abs(m)>.5+1e-8) return 1;
  gross+=price[t]*vol(m,eta); dis+=std::max(m,0.); i=j; }
 out[0]=gross; out[1]=dis; return i?2:0;
}

extern "C" int run_hindsight(int T,double cap,double step,double eta,double wear,const double* price,double* out){
 Grid g(cap,step); int n=g.n; std::vector<double> nx(n,NEG),cu(n); std::vector<uint8_t> pol(size_t(T)*n); nx[0]=0;
 for(int t=T-1;t>=0;t--){ for(int i=0;i<n;i++){ double best=NEG; int bj=i;
   for(int j:g.to[i]){ double m=g.e[i]-g.e[j]; double v=price[t]*vol(m,eta)-wear*std::max(m,0.)+nx[j];
    if(v>best+1e-9||(std::abs(v-best)<=1e-9&&std::abs(m)<std::abs(g.e[i]-g.e[bj])-1e-9)){best=v;bj=j;} }
   cu[i]=best; pol[size_t(t)*n+i]=bj; } nx.swap(cu); }
 int i=0; double gross=0,dis=0;
 for(int t=0;t<T;t++){ int j=pol[size_t(t)*n+i]; double m=g.e[i]-g.e[j]; gross+=price[t]*vol(m,eta); dis+=std::max(m,0.); i=j; }
 out[0]=gross; out[1]=dis; return i?2:0;
}

extern "C" int run_clock(int T,double cap,double step,double eta,int cs,int ds,const double* price,double* out){
 Grid g(cap,step); int i=0; double gross=0,dis=0;
 for(int t=0;t<T;t++){ int h=t%48,j=i; if(h>=cs&&h<cs+8) j=g.to[i].back(); if(h>=ds&&h<ds+8) j=g.to[i].front();
  double m=g.e[i]-g.e[j]; gross+=price[t]*vol(m,eta); dis+=std::max(m,0.); i=j; }
 out[0]=gross; out[1]=dis; return i?2:0;
}
