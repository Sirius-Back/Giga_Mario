// Read the MAF once, regenerate central windows from per-base cursors and
// check the ordering of each SQL parent independently on the two native axes.
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using Number=long long;
void check(bool ok,const char* why){if(!ok)throw runtime_error(why);}
struct Row{
    string axis,bases;
    int start,len,size,origin,step;
    bool minus;
    void read(string s){
        istringstream in(s);
        char tag,strand;
        in>>tag>>axis>>start>>len>>strand>>size>>bases;
        check(!in.fail()&&tag=='s'&&(strand=='+'||strand=='-')&&start>=0&&len>0&&
              start+len<=size&&len+count(bases.begin(),bases.end(),'-')==static_cast<Number>(bases.size()),"MAF row");
        minus=strand=='-';
        origin=minus?size-start-len:start;
        step=minus?-1:1;
    }
    int first()const{return minus?origin+len-1:origin;}
};
struct Segment{int x,endx,y,endy;};
struct Group{
    string dog,cat;
    int orientation=-1;
    bool ok=true;
    vector<Segment> blocks;
    void include(const Row& a,const Row& b){
        if(orientation<0){orientation=a.minus!=b.minus;dog=a.axis;cat=b.axis;}
        if(orientation!=(a.minus!=b.minus)||dog!=a.axis||cat!=b.axis)ok=false;
        blocks.push_back({a.origin,a.origin+a.len,b.origin,b.origin+b.len});
    }
    bool valid(){
        if(!ok)return false;
        sort(blocks.begin(),blocks.end(),[](auto a,auto b){return a.x<b.x;});
        for(size_t i=1;i<blocks.size();++i){
            auto a=blocks[i-1],b=blocks[i];
            if(a.endx>b.x)return false;
            if(orientation?a.y<b.endy:a.endy>b.y)return false;
        }
        return true;
    }
};
bool base(char c){return c=='A'||c=='C'||c=='G'||c=='T';}
int main(int argc,char** argv){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    check(argc==2,"Expected blocks.tsv");
    ifstream in(argv[1]);
    unordered_map<Number,pair<int,Number>> sql;
    string s;
    while(getline(in,s)){
        istringstream line(s);
        Number key,parent;
        int mlss,width;
        string score,identity;
        line>>key>>mlss>>score>>identity>>width>>parent;
        check(!line.fail()&&mlss==1985&&parent>0&&width>0&&
              sql.emplace(key,make_pair(width,parent)).second,"SQL key");
    }
    check(in.eof()&&!sql.empty(),"SQL read");
    map<string,int> axes;
    unordered_map<Number,Group> groups;
    Number k=0,records=0,n=0;
    Row a,b;
    bool second=false;
    const string dogs="canis_lupus_familiaris.",cats="felis_catus.";
    map<string,bool> autosomes;
    for(int i=1;i<=38;i++)autosomes[dogs+to_string(i)]=true;
    int limits[]={3,4,2,4,3,2};
    for(int i=0;i<6;i++)for(int j=1;j<=limits[i];j++)autosomes[cats+char('A'+i)+to_string(j)]=true;
    while(getline(cin,s)){
        if(s.rfind("a#",0)==0){
            check(!k&&!second&&s.rfind("a# id: ",0)==0,"header");
            k=stoll(s.substr(7));
            check(sql.count(k),"missing or duplicate MAF ID");
        }
        if(s.rfind("s ",0)!=0)continue;
        Row& r=second?b:a;
        r.read(s);
        check(k&&axes.emplace(r.axis,r.size).first->second==r.size,"axis length");
        second=!second;
        if(second)continue;
        if(a.axis.rfind(cats,0)==0)swap(a,b);
        auto [width,parent]=sql.at(k);
        check(a.axis.rfind(dogs,0)==0&&b.axis.rfind(cats,0)==0&&a.bases.size()==b.bases.size()
              &&(int)a.bases.size()==width,"axes or width");
        groups[parent].include(a,b);
        ++records;
        if(autosomes.count(a.axis)&&autosomes.count(b.axis)&&min(a.len,b.len)>=300){
            int x=a.first(),y=b.first(),run=0;
            vector<int> xs,ys,same(1);
            for(int j=0;j<=width;j++){
                char u=j==width?'-':toupper((unsigned char)a.bases[j]);
                char v=j==width?'-':toupper((unsigned char)b.bases[j]);
                if(base(u)&&base(v)){
                    xs.push_back(x);ys.push_back(y);
                    same.push_back(same.back()+(u==v));
                    ++run;
                }else if(run){
                    for(int w:{300,2048,8192})if(w<=run){
                        int left=(run-w)/2;
                        if(a.minus)left=run-w-left;
                        int right=left+w-1;
                        int equal=same[right+1]-same[left];
                        cout<<"W "<<n++<<" "<<k<<" "<<parent<<" "<<w<<" "
                            <<a.axis.substr(dogs.size())<<" "<<min(xs[left],xs[right])<<" "
                            <<b.axis.substr(cats.size())<<" "<<min(ys[left],ys[right])<<" "
                            <<(a.minus!=b.minus)<<" "<<equal<<"\n";
                    }
                    xs.clear();ys.clear();same.resize(1);run=0;
                }
                if(u!='-')x+=a.step;
                if(v!='-')y+=b.step;
            }
            check(x==a.first()+a.step*a.len&&y==b.first()+b.step*b.len,"position drift");
        }
        sql.erase(k);
        k=0;
    }
    check(cin.eof()&&!k&&!second&&sql.empty(),"incomplete MAF");
    Number bad=0;
    for(auto& entry:groups)if(!entry.second.valid()){cout<<"X "<<entry.first<<"\n";++bad;}
    cout<<"END "<<records<<" "<<groups.size()<<" "<<bad<<" "<<n<<" "<<axes.size()<<"\n";
}
