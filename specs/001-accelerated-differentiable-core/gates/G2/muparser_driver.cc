// Gate G2 review: the frozen solver's own expression parser, as WxExprFunc sets
// it up (src/lib/wxexprfunction.cc), behind a line protocol.
//
//   in:   one line per case:  STATEMENTS \t EXPRESSION
//         STATEMENTS is empty or statements separated by ';'
//   out:  one line per case:  the value at each point, %.17g, separated by
//         spaces; or "ERR " and the message
//
// The independent variables are t, x, y, z and the constants a, b, c, k. The
// points and the constants are fixed below and repeated in expressions.py.
#include <wxexprparser.h>
#include <wxexcept.h>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static const double POINTS[][4] = {      // t, x, y, z
  {0.0, 0.5, 1.25, 0.0}, {0.0, 1.0, 1.0, 0.0}, {0.0, 2.0, 0.75, 0.0},
  {0.0, 1.5, 3.0, 0.0}, {0.0, 3.0, 2.0, 0.0}};

int main()
{
  std::string line;
  while (std::getline(std::cin, line)) {
    std::string::size_type tab = line.find('\t');
    std::string pre = line.substr(0, tab), expr = line.substr(tab + 1);
    try {
      WxExprParser p;
      p.appendIndVar("t"); p.appendIndVar("x"); p.appendIndVar("y"); p.appendIndVar("z");
      p.addConstant("a", 1.5); p.addConstant("b", 0.25); p.addConstant("c", 3.0);
      p.addConstant("k", 2.0);
      std::string::size_type at = 0;
      while (at < pre.size()) {
        std::string::size_type end = pre.find(';', at);
        if (end == std::string::npos) end = pre.size();
        p.appendPreExpr(pre.substr(at, end - at));
        at = end + 1;
      }
      unsigned code = p.addExpr(expr);
      p.setup();
      std::string out;
      for (unsigned i = 0; i < sizeof(POINTS) / sizeof(POINTS[0]); ++i) {
        std::vector<double> iv(POINTS[i], POINTS[i] + 4);
        p.eval(iv);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s%.17g", i ? " " : "", p.result(code));
        out += buf;
      }
      std::cout << out << "\n";
    } catch (mu::ParserError& e) {
      std::cout << "ERR " << e.GetMsg() << "\n";
    } catch (std::exception& e) {
      std::string what = e.what();
      for (std::string::size_type i = 0; i < what.size(); ++i) if (what[i] == '\n') what[i] = ' ';
      std::cout << "ERR " << what << "\n";
    } catch (...) {
      std::cout << "ERR unknown exception\n";
    }
    std::cout.flush();
  }
  return 0;
}
