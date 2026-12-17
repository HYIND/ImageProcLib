#include <QApplication>
#include <QTranslator>

#include "mainwindow.h"

int main(int argc, char* argv[]) {
	QApplication app(argc, argv);

	QTranslator translator;
	if (translator.load(QStringLiteral(":/i18n/scan_zh_CN.qm"))) {
		app.installTranslator(&translator);
	}

	MainWindow window;
	window.show();
	return app.exec();
}
