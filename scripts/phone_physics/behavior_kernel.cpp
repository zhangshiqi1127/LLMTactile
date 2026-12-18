// The same contact model and integrator as contact_kernel::rollout, recording
// orientation and pad recession at camera timestamps for the observation loss.
#include "contact_kernel.cpp"

extern "C" int predict(int frames, int n, const double *t, const Vec *cloud,
                       const Config *c, const Shape *shape, const double *effort,
                       double *out) {
  Quat rot = shape->initial;
  State s{{c->x, c->y, .2 + shape->height}, {}, {}};
  Vec a=shape->axes;
  Vec I=Vec{a.y*a.y+a.z*a.z,a.x*a.x+a.z*a.z,a.x*a.x+a.y*a.y}*(.2*c->mass);
  Extra extra[3]{};
  Patch pads[3]{};
  Wrench w{};
  for (int i=0;i<frames;i++) {
    double *p=out+i*13;
    p[0]=s.pos.x;p[1]=s.pos.y;p[2]=s.pos.z;
    p[5]=rot.w;p[6]=rot.v.x;p[7]=rot.v.y;p[8]=rot.v.z;
    for(int j=0;j<2;j++){
      p[3+j]=w.normal[j];
      p[9+j]=extra[j].slip*1000;
      p[11+j]=extra[j].recession;
    }
    if(i+1==frames) break;
    double T=t[i+1]-t[i];
    int steps=std::ceil(T/c->step);
    double dt=T/steps;
    for(int j=0;j<steps;j++){
      w=contact(s,*c,pads,n,cloud+2*i*n,cloud+2*(i+1)*n,
                double(j)/steps,T,dt,effort[i]+(effort[i+1]-effort[i])*j/steps,
                *shape,rot,extra);
      s.v=s.v+w.force*(dt/c->mass);
      s.v.z-=9.81*dt;
      Vec omega=rot.inverse(s.w);
      Vec tau=rot.inverse(w.moment)-omega.cross({I.x*omega.x,I.y*omega.y,I.z*omega.z});
      s.w=s.w+rot.apply({tau.x/I.x,tau.y/I.y,tau.z/I.z})*dt;
      rot.advance(s.w,dt);
      s.pos=s.pos+s.v*dt;
      if (!std::isfinite(s.pos.sq())||s.v.sq()>64||s.w.sq()>1e6) return -1;
    }
  }
  return 0;
}
