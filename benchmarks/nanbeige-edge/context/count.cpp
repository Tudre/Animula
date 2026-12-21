#include "tokenizer/tokenizer.h"
#include <iostream>
int main(int argc, char** argv)
{
    trt_edgellm::tokenizer::Tokenizer tokenizer;
    if (argc != 2 || !tokenizer.loadFromHF(argv[1])) return 1;
    std::string line;
    while (std::getline(std::cin, line))
    {
        auto ids = tokenizer.encode(nlohmann::json::parse(line).get<std::string>(), false);
        std::cout << "IDS " << nlohmann::json(ids).dump() << std::endl;
    }
}
