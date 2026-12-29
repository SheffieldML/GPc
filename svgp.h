/* Command-line interface for SVGP (CIP-002A Phase 5) — ./svgp. */
#ifndef SVGP_H
#define SVGP_H

#include "CAdam.h"
#include "CClctrl.h"
#include "CSvgp.h"
#include "CSvgpStart.h"

int main(int argc, char* argv[]);

class CClsvgp : public CClctrl
{
public:
  CClsvgp(int argc, char** argv);
  void learn();
  void display();
  void helpInfo();
  void helpHeader();
};

#endif
