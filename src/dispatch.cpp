#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
#include <cstdio>

// Cell-side energy grid. Price states are deviation index d=0..10 and
// spike state s=0 (ordinary) or 1..4 (observed spike price).
static constexpr int ND=11, NS=5, NZ=55;
static constexpr double NEG=-1e100;
struct Grid {
 int n; std::vector<double> e; std::vector<std::vector<int>> to;
 std::vector<std::vector<double>> vol, discharge;
 Grid(double cap,double step,double eta): n(0) {
  for(int i=0;i*step<cap-1e-9;i++) e.push_back(i*step);
  e.push_back(cap); n=e.size();
  to.resize(n);vol.resize(n);discharge.resize(n);
  for(int i=0;i<n;i++) for(int j=0;j<n;j++) {
   double m=e[i]-e[j]; // positive = discharged energy at cell
   if(std::abs(m)<=.5+1e-9) {
    to[i].push_back(j);
    vol[i].push_back(m>=0?m*eta:m/eta);
    discharge[i].push_back(std::max(m,0.0));
   }
  }
 }
};

// Compute exact finite-horizon risk-neutral expected net margin policy,
// with zero terminal SOC. P is deviation transition, H[h] is probability
// of spike starting on transition INTO next interval h; Q gives spike prices.
extern "C" int solve_policy(int T,double cap,double step,double eta,double wear,
 const double* P,const double* H,double pend,const double* Q,const double* prices,
 uint8_t* policy,double* initial_value) {
 Grid g(cap,step,eta); int n=g.n;
 std::vector<double> next(n*NZ,NEG),cur(n*NZ), mix(n*ND*2), cont(n*ND*2);
 for(int z=0;z<NZ;z++) next[z]=0.0;
 for(int t=T-1;t>=0;t--) {
  int h=t%48, hnext=(h+1)%48;
  // Transition in spike status factors through previous ordinary vs active.
  for(int j=0;j<n;j++) for(int d=0;d<ND;d++) {
   const double* v=&next[(j*ND+d)*NS];
   double sv=0; for(int k=0;k<4;k++) sv+=Q[k]*v[k+1];
   mix[(j*ND+d)*2]= (1-H[hnext])*v[0]+H[hnext]*sv;
   mix[(j*ND+d)*2+1]=pend*v[0]+(1-pend)*sv;
  }
  for(int j=0;j<n;j++) for(int d=0;d<ND;d++){
   double a=0,b=0; for(int dp=0;dp<ND;dp++){
    double w=P[d*ND+dp]; a+=w*mix[(j*ND+dp)*2];b+=w*mix[(j*ND+dp)*2+1];
   }
   cont[(j*ND+d)*2]=a;cont[(j*ND+d)*2+1]=b;
  }
  for(int i=0;i<n;i++) for(int d=0;d<ND;d++) for(int s=0;s<NS;s++){
   int z=d*NS+s, bestj=i; double best=NEG, px=prices[h*NZ+z];
   const auto& js=g.to[i];const auto& vs=g.vol[i];const auto& ds=g.discharge[i];
   for(size_t k=0;k<js.size();k++){
    int j=js[k];
    // At terminal interval exact empty terminal constraint.
    if(t==T-1 && j!=0) continue;
    double v=px*vs[k]-wear*ds[k]+cont[(j*ND+d)*2+(s>0)];
    // Explicit tie-break: prefer smaller cell throughput; then smaller destination.
    if(v>best+1e-8 || (std::abs(v-best)<=1e-8 && (std::abs(g.e[j]-g.e[i])<std::abs(g.e[bestj]-g.e[i])-1e-9 ||
     (std::abs(std::abs(g.e[j]-g.e[i])-std::abs(g.e[bestj]-g.e[i]))<1e-9 && j<bestj)))){
      best=v;bestj=j;
    }
   }
   int idx=i*NZ+z;cur[idx]=best;policy[(size_t(t)*n+i)*NZ+z]=uint8_t(bestj);
  }
  next.swap(cur);
 }
 for(int z=0;z<NZ;z++) initial_value[z]=next[z];
 return n;
}

extern "C" int evaluate_policy(int T,int QN,double cap,double step,double eta,const uint8_t* states,
 const double* prices,const uint8_t* policy,double* out){
 Grid g(cap,step,eta);int n=g.n;
 for(int q=0;q<QN;q++){
  int i=0;double gross=0,dis=0;
  for(int t=0;t<T;t++){
   int z=states[size_t(q)*T+t],j=policy[(size_t(t)*n+i)*NZ+z];
   if(j>=n) return 1;
   double m=g.e[i]-g.e[j];
   if(std::abs(m)>.50000001) return 1;
   gross+=prices[(t%48)*NZ+z]*(m>=0?m*eta:m/eta);
   dis+=std::max(m,0.0);i=j;
  }
  if(i!=0) return 2;
  out[q*2]=gross;out[q*2+1]=dis;
 }
 return 0;
}

// Hindsight maximisation with identical grid, capacity and terminal boundary.
extern "C" int evaluate_pf(int T,int QN,double cap,double step,double eta,double wear,
 const uint8_t* states,const double* prices,double* out){
 Grid g(cap,step,eta);int n=g.n;
 std::vector<double> next(n),cur(n);
 for(int q=0;q<QN;q++){
  std::fill(next.begin(),next.end(),NEG); next[0]=0;
  for(int t=T-1;t>=0;t--){
   double px=prices[(t%48)*NZ+states[size_t(q)*T+t]];
   for(int i=0;i<n;i++){
    double best=NEG;
    const auto& js=g.to[i];const auto& vs=g.vol[i];const auto& ds=g.discharge[i];
    for(size_t k=0;k<js.size();k++){
      int j=js[k];double v=px*vs[k]-wear*ds[k]+next[j];
      if(v>best) best=v;
    }
    cur[i]=best;
   }
   next.swap(cur);
  }
  out[q]=next[0];
 }
 return 0;
}

extern "C" int evaluate_clock(int T,int QN,double cap,double step,double eta,const uint8_t* states,
 const double* prices,double* out){
 Grid g(cap,step,eta);int n=g.n;
 for(int q=0;q<QN;q++){
  int i=0;double gross=0,dis=0;
  for(int t=0;t<T;t++){
   int h=t%48,z=states[size_t(q)*T+t],j=i;
   // Limit charging in final day so battery can empty in the evening;
   // four-hour battery, four-hour discharge window.
   if(h>=20 && h<28) j=g.to[i].back();
   if(h>=34 && h<42) j=g.to[i].front();
   double m=g.e[i]-g.e[j];
   gross+=prices[h*NZ+z]*(m>=0?m*eta:m/eta);dis+=std::max(m,0.0);i=j;
  }
  if(i!=0) return 2;
  out[q*2]=gross;out[q*2+1]=dis;
 }
 return 0;
}
