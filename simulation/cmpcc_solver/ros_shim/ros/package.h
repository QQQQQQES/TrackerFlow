#pragma once
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace ros {
namespace package {

inline bool _exists(const std::string& p) {
    std::ifstream f(p);
    return f.good();
}

inline std::string getPath(const std::string& pkg) {
    const char* env = std::getenv("ROS_PACKAGE_PATH");
    if (env != nullptr) {
        std::stringstream ss(env);
        std::string item;
        while (std::getline(ss, item, ':')) {
            if (item.empty()) continue;
            std::string sub = item + "/" + pkg;
            if (_exists(sub + "/package.xml") || _exists(sub + "/config/mpcParameters.yaml")) {
                return sub;
            }
            if (_exists(item + "/package.xml") || _exists(item + "/config/mpcParameters.yaml")) {
                return item;
            }
        }
    }
    return ".";
}

}  // namespace package
}  // namespace ros
