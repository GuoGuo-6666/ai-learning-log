#include <iostream>
#include <string>

using namespace std;

int main(){
    string name;
    int age;
    cout << "请输入名字: ";
    cin >> name ;
    cout << "请输入年龄: ";
    cin >> age ;
    
    cout << name << "今年" << age << "岁" << endl;
    return 0;
    
}